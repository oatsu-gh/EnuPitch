#! /usr/bin/env python3
# coding: utf-8
# Copyright (c) 2023-2026 oatsu
"""
1. UTAUプラグインのテキストファイルを読み取る。
2. LABファイル→f0ファイル
3. f0をUTAUのピッチとして書き戻す。
"""
import logging
import shutil
import sys
from datetime import datetime
from glob import glob
from os import chdir, makedirs
from os.path import abspath, basename, dirname, exists, join
from sys import argv
from tempfile import mkdtemp
from typing import Iterable, List

import colored_traceback.always  # pylint: disable=unused-import
import numpy as np
import utaupy
import yaml

logging.basicConfig(stream=sys.stdout,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    level=logging.INFO)

# ENUNUのフォルダ直下にあるフォルダやファイルをimportできるようにする
sys.path.append(dirname(abspath(__file__)))
import enulib  # pylint: disable=C0413
from enulib.f0_engine import F0Engine, repair_timing  # pylint: disable=C0413
from enulib.nnmnkwii_lite import hts  # pylint: disable=C0413

VERSION = '0.3.0'
MODEL_NAME = 'ENUNU_NamineRitsuCC_#4230_5styles_WD_HN-uSFGAN_BEAT'


def packed_model_exists(voice_dir: str) -> bool:
    """フォルダ内にNNSVSモデルがあるかどうかを返す

    Args:
        dir (str): Path of the directory
    """
    # SPSVSクラスを使う際に必要なNNSVSモデル用のファイル(の一部)
    required_files = {'config.yaml', 'qst.hed'}
    # 全ての要求ファイルがフォルダ内に存在するか調べて返す
    return all(map(exists, [join(voice_dir, p) for p in required_files]))


def find_table(model_dir: str) -> str:
    """ 歌詞→音素の変換テーブルを探す
    """
    table_files = glob(join(model_dir, '*.table'))
    if len(table_files) == 0:
        raise FileNotFoundError(f'Table file does not exist in {model_dir}.')
    elif len(table_files) > 1:
        logging.warning('Multiple table files are found. : %s', table_files)
    logging.info('Using %s', basename(table_files[0]))
    return table_files[0]


def mono_label(labels) -> str:
    """フルラベルをモノラベルの文字列に変換する。"""
    return '\n'.join(
        f'{start} {end} {enulib.f0_engine.get_phoneme(context)}'
        for start, end, context in labels)


class EnuPitch(F0Engine):
    """拡張機能を呼び出しながらf0を生成するクラス。

    Args:
        model_dir (str): config.yaml と変換済みのONNXモデルがあるフォルダ
    """

    def __init__(self, model_dir: str, **kwargs):
        super().__init__(model_dir, **kwargs)
        self.path_ust = None
        self.path_table = None
        self.path_full_score = None
        self.path_mono_score = None
        self.path_full_timing = None
        self.path_mono_timing = None
        self.path_f0 = None
        self.path_feedback = None

    def set_paths(self, temp_dir, songname, path_feedback=None):
        """ファイル入出力のPATHを設定する
        """
        self.path_ust = join(temp_dir, f'{songname}_temp.ust')
        self.path_table = join(temp_dir, f'{songname}_temp.table')
        self.path_full_score = join(temp_dir, f'{songname}_score.full')
        self.path_mono_score = join(temp_dir, f'{songname}_score.lab')
        self.path_full_timing = join(temp_dir, f'{songname}_timing.full')
        self.path_mono_timing = join(temp_dir, f'{songname}_timing.lab')
        self.path_f0 = join(temp_dir, f'{songname}_acoustic_f0.csv')
        if path_feedback is not None:
            self.path_feedback = path_feedback

    def get_extension_path_list(self, key) -> List[str]:
        """
        拡張機能のパスのリストを取得する。
        パスが複数指定されていてもひとつしか指定されていなくてもループできるように、リストを返す。
        """
        # 拡張機能の項目や目的の拡張機能がなければ空のリストを返す。
        extension_list = (self.config.get('extensions') or {}).get(key)
        if extension_list is None:
            return []
        if extension_list == "":
            return []
        if isinstance(extension_list, str):
            return [extension_list]
        if isinstance(extension_list, Iterable):
            return list(extension_list)
        # 空文字列でもNULLでもリストでも文字列でもない場合
        raise TypeError(
            'Extension path must be null or strings or list, '
            f'not {type(extension_list)} for {extension_list}'
        )

    def edit_ust(self, ust: utaupy.ust.Ust, key='ust_editor') -> utaupy.ust.Ust:
        """
        合成前に、外部ツールでUSTを編集する。
        複数ツール
        """
        # UST加工ツールのパスを取得
        extension_list = self.get_extension_path_list(key)
        # UST加工ツールが指定されていない時はSkip
        if len(extension_list) == 0:
            return ust

        # 念のためustファイルを最新データで上書きする
        ust.write(self.path_ust)
        # 外部ツールで ust を編集
        for path_extension in extension_list:
            self.logger.info('Editing UST with %s', path_extension)
            enulib.extensions.run_extension(
                path_extension,
                ust=self.path_ust,
                table=self.path_table,
                feedback=self.path_feedback
            )
        # 編集後のustファイルを読み取る
        ust = utaupy.ust.load(self.path_ust)
        return ust

    def edit_score(self, score_labels, key='score_editor'):
        """
        USTから変換して生成したフルラベルを外部ツールで編集する。
        """
        # LAB加工ツールのパスを取得
        extension_list = self.get_extension_path_list(key)
        # LAB加工ツールが指定されていない時はSkip
        if len(extension_list) == 0:
            return score_labels
        # 外部ツールでラベルを編集
        for path_extension in extension_list:
            self.logger.info('Editing LAB (score) with %s', path_extension)
            enulib.extensions.run_extension(
                path_extension,
                ust=self.path_ust,
                table=self.path_table,
                feedback=self.path_feedback,
                full_score=self.path_full_score
            )
        score_labels = hts.load(self.path_full_score).round_()
        return score_labels

    def edit_timing(self, duration_modified_labels, key='timing_editor'):
        """
        外部ツールでタイミング編集する
        """
        # タイミング加工ツールのパスを取得
        extension_list = self.get_extension_path_list(key)
        # 指定されていない場合はSkip
        if len(extension_list) == 0:
            return duration_modified_labels

        # 複数ツールのすべてについて処理実施する
        for path_extension in extension_list:
            print(f'Editing timing with {path_extension}')
            # 変更前のモノラベルを読んでおく
            with open(self.path_mono_timing, encoding='utf-8') as f:
                str_mono_old = f.read()
            enulib.extensions.run_extension(
                path_extension,
                ust=self.path_ust,
                table=self.path_table,
                feedback=self.path_feedback,
                full_score=self.path_full_score,
                mono_score=self.path_mono_score,
                full_timing=self.path_full_timing,
                mono_timing=self.path_mono_timing
            )
            # 変更後のモノラベルを読む
            with open(self.path_mono_timing, encoding='utf-8') as f:
                str_mono_new = f.read()
            # モノラベルの時刻が変わっていたらフルラベルに転写して、
            # そうでなければフルラベルの時刻をモノラベルに転写する。
            # NOTE: 歌詞は編集していないという前提で処理する。
            if enulib.extensions.str_has_been_changed(str_mono_old, str_mono_new):
                enulib.extensions.merge_mono_time_change_to_full(
                    self.path_mono_timing, self.path_full_timing)
            else:
                enulib.extensions.merge_full_time_change_to_mono(
                    self.path_full_timing, self.path_mono_timing)

        # 編集後のfull_timing を読み取る
        duration_modified_labels = hts.load(self.path_full_timing).round_()
        return duration_modified_labels

    def edit_f0(self, f0: np.ndarray, key='acoustic_editor'):
        """
        外部ツールでf0を編集する。UTAUへのピッチの書き戻しもここで行う。

        NOTE: f0以外の特徴量 (mgc, vuv, bap) は推論しないので渡さない。
        """
        np.savetxt(self.path_f0, f0, fmt="%.16f", delimiter=",")
        for path_extension in self.get_extension_path_list(key):
            print(f'Editing f0 with {path_extension}')
            enulib.extensions.run_extension(
                path_extension,
                ust=self.path_ust,
                table=self.path_table,
                feedback=self.path_feedback,
                full_score=self.path_full_score,
                mono_score=self.path_mono_score,
                full_timing=self.path_full_timing,
                mono_timing=self.path_mono_timing,
                f0=self.path_f0
            )

    def generate_f0(self, labels):
        """フルラベルからf0を生成する。

        Args:
            labels (hts.HTSLabelFile): HTS labels
        """
        # 発声タイミングを推論する (labels の時刻はこの中で丸められる)
        timing_labels = self.predict_timing(labels)
        total_time = labels.end_times[-1]
        with open(self.path_mono_score, 'w', encoding='utf-8') as f:
            f.write(mono_label(labels))
        with open(self.path_mono_timing, 'w', encoding='utf-8') as f:
            f.write(mono_label(timing_labels))
        with open(self.path_full_timing, 'w', encoding='utf-8') as f:
            f.write(str(timing_labels))

        # 外部で加工した結果でタイミング情報を置換
        timing_labels = self.edit_timing(timing_labels)
        # 加工によって時刻の逆転や隙間ができていたら直す
        timing_labels.frame_shift = self.hts_frame_shift
        repair_timing(timing_labels, total_time)
        # 以降の拡張機能がf0と同じ時刻を参照できるように書き出しておく
        with open(self.path_mono_timing, 'w', encoding='utf-8') as f:
            f.write(mono_label(timing_labels))
        with open(self.path_full_timing, 'w', encoding='utf-8') as f:
            f.write(str(timing_labels))

        self.logger.info('Predicting f0')
        self.edit_f0(self.predict_f0(timing_labels))


def find_model_dir(voice_dir: str) -> str:
    """NNSVSモデルがあるフォルダを探す。"""
    # ENUNU>=1.0.0 または SimpleEnunu 用に作成されたNNSVSモデルの場合
    if packed_model_exists(join(voice_dir, 'model')):
        return join(voice_dir, 'model')
    if packed_model_exists(voice_dir):
        return voice_dir
    raise FileNotFoundError(f'モデルが見つかりません。({voice_dir})')


def main(path_plugin: str):
    """
    UTAUプラグインのファイルにピッチを書き込む
    """
    # USTの形式のファイルでなければエラー
    if not path_plugin.lower().endswith(('.tmp', '.ust')):
        raise ValueError('Input file must be UST or TMP(plugin).')
    # カレントディレクトリを変更する前に絶対パスにしておく
    path_plugin = abspath(path_plugin)

    voice_dir = abspath(join(dirname(__file__), 'model', MODEL_NAME))
    model_dir = find_model_dir(voice_dir)

    # カレントディレクトリを音源フォルダに変更する
    chdir(voice_dir)

    # 一時フォルダを作成する
    songname = f"temp__{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    temp_dir = join(mkdtemp(prefix='enupitch-'), f'{songname}_enutemp')
    makedirs(temp_dir, exist_ok=True)

    # モデルを読み取る
    logging.info('Loading models')
    engine = EnuPitch(model_dir)
    engine.set_paths(temp_dir=temp_dir, songname=songname,
                     path_feedback=path_plugin)

    # NOTE: 後方互換のため
    # enuconfigが存在する場合、そこに記載されている拡張機能のパスをconfigに追加する
    if exists(join(voice_dir, 'enuconfig.yaml')):
        with open(join(voice_dir, 'enuconfig.yaml'), encoding='utf-8') as f:
            engine.config['extensions'] = yaml.safe_load(f).get('extensions')

    # USTを一時フォルダに複製
    logging.info('Copying UST')
    shutil.copy2(path_plugin, engine.path_ust)
    # Tableファイルを一時フォルダに複製
    logging.info('Copying Table')
    shutil.copy2(find_table(model_dir), engine.path_table)

    # USTファイルを編集する
    ust = utaupy.ust.load(engine.path_ust)
    # 1ノートだけだと言語特徴量を計算できないので、後ろに休符を足す
    if len(ust.notes) == 1:
        ust.notes.append(utaupy.ust.Note())
        ust.notes[-1].lyric = 'R'
        ust.reload_tempo()
        ust.write(engine.path_ust)
    ust = engine.edit_ust(ust)
    if all(note.lyric.strip(' 　') in ('', 'R') for note in ust.notes):
        logging.warning('選択範囲に歌詞のあるノートがないので、何もせずに終了します。')
        return
    ust.write(engine.path_ust)

    # UST → LAB の変換をする
    logging.info('Converting UST -> LAB')
    enulib.utauplugin2score.utauplugin2score(
        engine.path_ust,
        engine.path_table,
        engine.path_full_score,
        strict_sinsy_style=False
    )

    # フルラベルファイルを読み取る
    logging.info('Loading LAB')
    labels = hts.load(engine.path_full_score)

    # LABファイルを編集する。
    labels = engine.edit_score(labels)

    # f0を生成してUTAUに書き戻す
    logging.info('Generating F0')
    engine.generate_f0(labels)


if __name__ == '__main__':
    print(f'_____ξ >ヮ<)ξ < EnuPitch {VERSION}________')
    main(argv[1])
