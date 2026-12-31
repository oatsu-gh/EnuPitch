#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
NNSVSモデルのうち、f0の生成に必要な部分だけを ONNX Runtime で推論する。

timelag → duration → acousticモデル内の lf0_model の順に推論する。
mgc, bap, vuv, ボコーダは f0 の生成に不要なので一切読み込まない。
PyTorch と NNSVS にも依存しない。

前処理と後処理は NNSVS (https://github.com/oatsu-gh/nnsvs) の
nnsvs/gen.py, nnsvs/io/hts.py と同じ計算をする。
NNSVS: Copyright (c) 2020 Ryuichi Yamamoto (MIT License)

ONNXモデルは convert_model_to_onnx.py で事前に作成しておく。
"""
import logging
import re
from os.path import exists, join

import numpy as np
import onnxruntime
import yaml
from nnmnkwii.frontend import merlin as fe
from nnmnkwii.io import hts
from nnmnkwii.preprocessing.f0 import interp1d
from scipy import signal

ONNX_FILES = {
    'timelag': 'timelag_model.onnx',
    'duration': 'duration_model.onnx',
    'lf0': 'lf0_model.onnx',
}

# 休符と無声音
UNVOICED_PHONEMES = {
    'sil', 'pau', 'br', 'cl', 'xx',
    'A', 'I', 'U', 'E', 'O', 'f', 'p', 'py', 's', 'sh', 'ts', 'ch',
    't', 'ty', 'k', 'ky', 'h', 'hy'
}


def is_silence(context: str) -> bool:
    """フルラベルの1行が休符かどうかを返す"""
    return '-sil' in context or '-pau' in context


def get_phoneme(context: str) -> str:
    """フルラベルの1行から現在の音素を取り出す"""
    match = re.search(r'-(.+?)\+', context)
    return match.group(1) if match else 'xx'


def get_note_indices(labels) -> list:
    """各ノートの最初の音素のインデックスを返す。

    タイミング推定前のラベルでは、同じノートの音素は開始時刻がすべて同じ。
    """
    starts = labels.start_times
    return [0] + [i for i in range(1, len(labels)) if starts[i] != starts[i - 1]]


def get_pitch_indices(binary_dict, numeric_dict) -> list:
    """言語特徴量のうち、音高(前・現在・次のノート)の列番号を返す。"""
    pitch_indices = []
    for i in range(len(numeric_dict)):
        if not numeric_dict[i][1].pattern.startswith(('/D', '/E', '/F')):
            break
        pitch_indices.append(len(binary_dict) + i)
    if len(pitch_indices) == 0:
        raise ValueError('hedファイルの数値特徴量の先頭に音高がありません。')
    return pitch_indices


def midi_to_continuous_lf0(notenums: np.ndarray) -> np.ndarray:
    """ノート番号の列を対数f0に変換し、休符の部分を補間する。"""
    lf0 = np.zeros(len(notenums))
    voiced = notenums > 0
    lf0[voiced] = np.log(440.0 * 2.0 ** ((notenums[voiced] - 69.0) / 12.0))
    return interp1d(lf0, kind='slinear')


def lowpass_filter(x: np.ndarray, fs: int, cutoff: float, order: int = 5) -> np.ndarray:
    """ゼロ位相のローパスフィルタ"""
    b, a = signal.butter(order, [cutoff / (fs // 2)], 'lowpass')
    # 短すぎるとフィルタをかけられない
    if len(x) <= max(len(a), len(b)) * (order // 2 + 1):
        return x
    return signal.filtfilt(b, a, x)


def repair_boundaries(boundaries, min_lengths) -> np.ndarray:
    """区間の境界を、逆転や長さ不足がないように最小限だけ動かす。

    先頭は0に、末尾は元の位置に固定するので、全体の長さは変わらない。
    (最低限必要な長さの合計が全体より長い場合だけ、末尾が後ろに延びる。)

    boundaries : 境界の位置。長さは区間数+1。
    min_lengths: 各区間の最低限の長さ
    """
    result = np.asarray(boundaries, dtype=np.int64).copy()
    min_lengths = np.asarray(min_lengths, dtype=np.int64)
    assert len(result) == len(min_lengths) + 1
    result[0] = 0
    result[-1] = max(result[-1], min_lengths.sum())
    # 前から順に、直前の境界に近すぎるものを後ろにずらす
    for i in range(1, len(result) - 1):
        result[i] = max(result[i], result[i - 1] + min_lengths[i - 1])
    # 後ろから順に、直後の境界に近すぎるものを前にずらす
    for i in range(len(result) - 2, 0, -1):
        result[i] = min(result[i], result[i + 1] - min_lengths[i])
    return result


def repair_timing(labels, total_time: int):
    """音素の時刻を、隙間・重複・逆転がなく 0 から total_time までを埋めるように直す。

    f0の時刻は「何番目のフレームか」だけで決まるので、ラベルに隙間や重複があったり
    先頭が0でなかったりすると、それ以降のf0がすべてノート位置からずれてしまう。
    """
    shift = labels.frame_shift
    times = np.append(np.asarray(labels.start_times), total_time)
    frames = repair_boundaries(
        np.round(times / shift).astype(np.int64), np.ones(len(labels)))
    labels.start_times = [int(t) * shift for t in frames[:-1]]
    labels.end_times = [int(t) * shift for t in frames[1:]]
    return labels


class F0Engine:
    """NNSVSモデルからf0だけを推論するクラス

    Args:
        model_dir: config.yaml や変換済みのONNXモデルがあるフォルダ
        seed     : f0推論に使う乱数のシード。Noneのときは毎回異なる。
    """

    def __init__(self, model_dir: str, seed=None):
        self.logger = logging.getLogger('enupitch')
        self.model_dir = model_dir
        with open(join(model_dir, 'config.yaml'), encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        self.frame_period = self.config.get('frame_period', 5)
        self.hts_frame_shift = int(self.frame_period * 1e4)
        if self.config.get('acoustic', {}).get('relative_f0', False):
            raise ValueError('relative_f0 が有効なモデルには対応していません。')

        self.binary_dict, self.numeric_dict = \
            hts.load_question_set(join(model_dir, 'qst.hed'))
        self.pitch_indices = get_pitch_indices(
            self.binary_dict, self.numeric_dict)

        self.sessions = {k: self._load_onnx(v) for k, v in ONNX_FILES.items()}
        self.lf0_meta = \
            self.sessions['lf0'].get_modelmeta().custom_metadata_map
        self.scalers = {
            f'{io}_{name}': self._load_scaler(io, name)
            for io in ('in', 'out')
            for name in ('timelag', 'duration', 'acoustic')}
        self.rng = np.random.default_rng(seed)

    def _load_onnx(self, name):
        path = join(self.model_dir, name)
        if not exists(path):
            raise FileNotFoundError(
                f'ONNXモデルがありません。convert_model_to_onnx.py で変換してください。({path})')
        # 日本語を含むパスでも読めるように、パスではなく中身を渡す
        with open(path, 'rb') as f:
            return onnxruntime.InferenceSession(
                f.read(), providers=['CPUExecutionProvider'])

    def _load_scaler(self, io, name):
        """(scale, offset) を返す。x * scale + offset で変換する。"""
        offset = 'min' if io == 'in' else 'mean'
        prefix = join(self.model_dir, f'{io}_{name}_scaler_')
        return np.load(f'{prefix}scale.npy'), np.load(f'{prefix}{offset}.npy')

    def _linguistic_features(self, labels, name, **kwargs):
        """ラベルを正規化済みの言語特徴量に変換する。"""
        raw = fe.linguistic_features(
            labels, self.binary_dict, self.numeric_dict,
            frame_shift=self.hts_frame_shift, **kwargs)
        x = raw.copy()
        if self.config.get('log_f0_conditioning', True):
            for idx in self.pitch_indices:
                x[:, idx] = midi_to_continuous_lf0(raw[:, idx])
        scale, offset = self.scalers[f'in_{name}']
        x = x * scale + offset
        # 音高以外の特徴量を学習データの範囲に収める
        if self.config.get(name, {}).get('force_clip_input_features', True):
            clipped = np.clip(x, 0, 1)
            clipped[:, self.pitch_indices] = x[:, self.pitch_indices]
            x = clipped
        return x.astype(np.float32)

    def _predict_phoneme_level(self, labels, name):
        """timelag または duration を推論して (平均, 分散) を返す。

        混合密度ネットワークでないモデルの場合、分散はNone。
        """
        x = self._linguistic_features(
            labels, name, add_frame_features=False, subphone_features=None)
        outputs = self.sessions[name].run(None, {'x': x[None]})
        scale, mean = self.scalers[f'out_{name}']
        mu = outputs[0][0] * scale + mean
        if len(outputs) == 1:
            return mu, None
        return mu, np.maximum((outputs[1][0] * scale) ** 2, 1e-14)

    def predict_timelag(self, labels) -> np.ndarray:
        """ノートごとの発声タイミングのずれ[100ns]を推論する。"""
        note_labels = labels[get_note_indices(labels)]
        lag = np.round(self._predict_phoneme_level(note_labels, 'timelag')[0])
        config = self.config.get('timelag', {})
        allowed_range = config.get('allowed_range', [-20, 20])
        allowed_range_rest = config.get('allowed_range_rest', [-40, 40])
        for i, context in enumerate(note_labels.contexts):
            lag[i] = np.clip(
                lag[i],
                *(allowed_range_rest if is_silence(context) else allowed_range))
        return lag.reshape(-1) * self.hts_frame_shift

    def predict_timing(self, labels):
        """音素の発声タイミングを推論したラベルを返す。

        Ref : https://arxiv.org/abs/2108.02776
        """
        shift = self.hts_frame_shift
        labels.frame_shift = shift
        labels.round_()
        lag = self.predict_timelag(labels)
        mu_all, sigma_sq_all = self._predict_phoneme_level(labels, 'duration')
        note_indices = get_note_indices(labels) + [len(labels)]

        starts = []
        for i, (begin, end) in enumerate(zip(note_indices[:-1], note_indices[1:])):
            note_start, note_end = labels.start_times[begin], labels.end_times[begin]
            next_lag = lag[i + 1] if i + 1 < len(lag) else 0
            # 発声タイミングのずれを考慮したノート長 eq (11)
            length = max((note_end - note_start - lag[i] + next_lag) / shift, 1)
            start = min(note_start + lag[i], note_end - shift * (end - begin))
            start = max(start, starts[-1] + shift if starts else 0)
            mu = mu_all[begin:end].reshape(-1)
            if sigma_sq_all is None:
                mu = np.maximum(np.round(mu), 1)
                durations = length * mu / mu.sum()
            else:
                # eq (16), (17)
                sigma_sq = sigma_sq_all[begin:end].reshape(-1)
                durations = mu + sigma_sq * (length - mu.sum()) / sigma_sq.sum()
                # 短いノートなどで負の長さになったときは単純に伸縮する eq (12)
                if np.any(durations <= 0):
                    mu = np.maximum(mu, 1e-3)
                    durations = length * mu / mu.sum()
            durations = np.maximum(np.round(durations), 1)
            starts += list(start + shift * np.append(0, np.cumsum(durations)[:-1]))

        result = labels[:]
        total_time = labels.end_times[-1]
        result.start_times = [int(t) for t in starts]
        result.end_times = [int(t) for t in starts[1:]] + [total_time]
        return repair_timing(result, total_time)

    def predict_lf0(self, labels):
        """フレームごとの対数f0を推論する。(対数f0, 有声フレームかどうか) を返す。"""
        x = self._linguistic_features(
            labels, 'acoustic', add_frame_features=True,
            subphone_features=self.config.get('acoustic', {}).get(
                'subphone_features', 'coarse_coding'))
        # フレーム数が reduction_factor の倍数になるように末尾を延長する
        n_frames = len(x)
        factor = int(self.lf0_meta['reduction_factor'])
        n_pad = -n_frames % factor
        x = np.concatenate([x, np.repeat(x[-1:], n_pad, axis=0)])
        # 自己回帰の入力にかけるドロップアウト (NNSVSでは推論時にも有効)
        n_steps, rate = len(x) // factor, float(self.lf0_meta['dropout'])
        mask = (self.rng.random((n_steps, 1, 1)) >= rate) / (1 - rate)
        lf0 = self.sessions['lf0'].run(
            None, {'x': x[None], 'dropout_mask': mask.astype(np.float32)})[0]
        scale, mean = self.scalers['out_acoustic']
        idx = int(self.lf0_meta['out_lf0_idx'])
        lf0 = lf0.reshape(-1)[:n_frames].astype(np.float64)
        lf0 = lf0 * scale.reshape(-1)[idx] + mean.reshape(-1)[idx]
        voiced = np.concatenate([
            np.full((end - start) // self.hts_frame_shift,
                    get_phoneme(context) not in UNVOICED_PHONEMES)
            for start, end, context in labels])
        return lf0, voiced

    def predict_f0(self, labels, smoothing_cutoff=20) -> np.ndarray:
        """発声タイミングが確定したラベルから、連続なf0[Hz]を推論する。"""
        lf0, voiced = self.predict_lf0(labels)
        # 無声区間はf0が不安定なので、前後の有声区間から補間する
        if np.any(voiced):
            lf0 = interp1d(np.where(voiced, lf0, 0), kind='slinear')
        fs = int(1000 / self.frame_period)
        return np.exp(lowpass_filter(lf0, fs, smoothing_cutoff))
