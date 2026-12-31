#!/usr/bin/env python3
# Copyright (c) 2022-2026 oatsu
"""
ENUNUで合成したf0をUTAUのピッチ曲線としてフィードバックする。

UTAUのGUI上に表示できるピッチ点の密度には限界があるため、
f0の極値・変曲点・ノート境界だけをピッチ点として残し、
点と点の間は、元のf0に最も近くなる形状(PBM)の曲線でつなぐ。
"""
from argparse import ArgumentParser

import numpy as np
import utaupy

FRAME_PERIOD = 5  # ms
# 極値の間の音高差がこれより小さいときは変曲点を追加しない [10cent]
INFLECTION_MIN_HEIGHT = 1.0
# ピッチ点どうしの最小間隔 [ms]
MIN_INTERVAL = 10

# UTAUのピッチ曲線の形状。x, y ともに 0 から 1 に規格化したもの。
PITCH_SHAPES = {
    '': lambda x: (1 - np.cos(np.pi * x)) / 2,  # S字: 両端がなだらか
    'j': lambda x: 1 - np.cos(np.pi * x / 2),   # J字: 始点がなだらかで終点が急
    'r': lambda x: np.sin(np.pi * x / 2),       # R字: 始点が急で終点がなだらか
    's': lambda x: x,                           # 直線
}


def load_f0(path_f0, frame_period=FRAME_PERIOD):
    """f0のファイルを読み取って、音高[10cent]と時刻[ms]の一覧を返す。

    音高はA4を0とする。無声(f0<=0)の部分は前後から補間する。
    """
    f0 = np.loadtxt(path_f0, dtype=np.float64, ndmin=1)
    times = np.arange(len(f0)) * float(frame_period)
    voiced = np.isfinite(f0) & (f0 > 0)
    if not np.any(voiced):
        raise ValueError('f0がすべて無声なので、ピッチを書き込めません。')
    pitch = np.interp(times, times[voiced], 120 * np.log2(f0[voiced] / 440))
    return pitch, times


def find_extrema(values) -> list:
    """極大値と極小値のインデックスを返す。同じ値が続くときは中央を返す。"""
    delta = np.sign(np.diff(values))
    moving = np.flatnonzero(delta)
    return [int((i + 1 + j) // 2) for i, j in zip(moving[:-1], moving[1:])
            if delta[i] != delta[j]]


def find_inflections(values, extrema) -> list:
    """隣り合う極値の間にある変曲点のインデックスを返す。

    音高差の小さい区間の変曲点は、聴感上も表示上も意味がないので無視する。
    """
    if len(values) < 5:
        return []
    # フレーム単位の細かいギザギザを変曲点とみなさないように軽くならす
    padded = np.pad(values, 2, mode='reflect', reflect_type='odd')
    smooth = np.convolve(padded, np.array([1, 4, 6, 4, 1]) / 16, mode='valid')
    slope = np.gradient(smooth)
    # 傾きの極値が変曲点
    candidates = np.array(find_extrema(slope), dtype=int)
    result = []
    edges = [0] + list(extrema) + [len(values) - 1]
    for start, end in zip(edges[:-1], edges[1:]):
        if abs(values[end] - values[start]) < INFLECTION_MIN_HEIGHT:
            continue
        inside = candidates[(candidates > start) & (candidates < end)]
        # 音高差のほとんどない隣どうしの変曲点は、傾きが急なほうだけ残す
        kept = []
        for i in inside:
            if kept and abs(values[i] - values[kept[-1]]) < INFLECTION_MIN_HEIGHT:
                if abs(slope[i]) > abs(slope[kept[-1]]):
                    kept[-1] = i
            else:
                kept.append(i)
        result += [int(i) for i in kept]
    return result


def select_points(times, extrema, inflections, start, end) -> list:
    """ノート内[ms]のピッチ点の時刻を選ぶ。両端の時刻は必ず含む。

    間隔が狭すぎる点は、変曲点よりも極値を優先して残す。
    """
    points = [start, end]
    for indices in (extrema, inflections):
        for i in indices:
            if all(abs(times[i] - t) >= MIN_INTERVAL for t in points) \
                    and start < times[i] < end:
                points.append(float(times[i]))
    return sorted(points)


def choose_shape(pitch, times, start, end) -> str:
    """2点間をつなぐ曲線の形状のうち、元の音高に最も近いものを返す。"""
    y_start, y_end = np.interp([start, end], times, pitch)
    x = np.arange(start, end, 1.0)
    if len(x) < 2:
        return ''
    target = np.interp(x, times, pitch)
    x = (x - start) / (end - start)
    errors = {
        shape: float(np.sum((y_start + (y_end - y_start) * func(x) - target) ** 2))
        for shape, func in PITCH_SHAPES.items()}
    return min(errors, key=errors.get)


def is_rest(note) -> bool:
    """休符かどうか"""
    return 'R' in note.lyric or note.lyric.strip(' 　') in ('', '-')


def clear_pitch(note):
    """休符のピッチをなくす。"""
    note['PBS'] = '0;0'
    note['PBW'] = '40'
    note['PBY'] = '0'
    note['PBM'] = ''


def repair_pitch_fall(points, height, shapes, extremum_times):
    """休符の直前で音程が下がるのを直す。(リストを直接書き換える)

    最後の点が0を下回らないようにする。
    最後の極値から下がり続けて終わるときは、下がる途中の変曲点も取り除く。
    """
    if height[-1] >= 0:
        return
    falling = height[-1] < height[-2]
    height[-1] = 0
    while falling and len(points) > 2 and points[-2] not in extremum_times:
        del points[-2], height[-2], shapes[-1]
        # 元のf0とは違う動きになるのでS字でつなぐ
        shapes[-1] = ''


def write_pitch(ust, pitch, times):
    """ノートごとにピッチ点を登録する。

    ノートの開始時刻から終了時刻までを、そのノートのピッチ点で表す。
    時刻はすべて曲の先頭からの累積で計算してからノート先頭基準に直すので、
    整数に丸めた誤差が後ろのノートに累積することはない。
    """
    extrema = find_extrema(pitch)
    inflections = find_inflections(pitch, extrema)
    extremum_times = {float(times[i]) for i in extrema}

    end = 0.0
    rests = [is_rest(note) for note in ust.notes]
    for i, note in enumerate(ust.notes):
        start, end = end, end + note.length_ms
        if rests[i]:
            clear_pitch(note)
            continue
        points = select_points(times, extrema, inflections, start, end)
        # UTAUの音階番号69がA4
        height = [float(y) - 10 * (note.notenum - 69)
                  for y in np.interp(points, times, pitch)]
        shapes = [choose_shape(pitch, times, t0, t1)
                  for t0, t1 in zip(points[:-1], points[1:])]
        if i + 1 < len(rests) and rests[i + 1]:
            repair_pitch_fall(points, height, shapes, extremum_times)
        offsets = [round(t - start) for t in points]
        # UTAUの最初のピッチ点は直前のノートの音高、最後のピッチ点は 0 に固定されるので、
        # 幅0の区間を両端に足して、ノート両端の音高を自由に決められるようにする。
        note.pbs = [0, 0]
        note.pbw = [0] + [t1 - t0 for t0, t1 in zip(offsets[:-1], offsets[1:])] + [0]
        note.pby = height + [0]
        note.pbm = [''] + shapes + ['']


def main(path_f0, path_plugin):
    """f0をUTAUのピッチに変換して、プラグイン用一時ファイルを上書きする。
    """
    ust = utaupy.utauplugin.load(path_plugin)
    pitch, times = load_f0(path_f0)
    print('各ノートにピッチ点を登録します。')
    write_pitch(ust, pitch, times)
    print('TMPファイルを上書きします。')
    ust.write(path_plugin)
    print('完了しました。')


if __name__ == '__main__':
    print('f0_feedbacker.py (2026-12-31) ---------------------------')
    parser = ArgumentParser()
    parser.add_argument('--f0', help='f0.csvのパス')
    parser.add_argument('--feedback', help='UTAUにフィードバックするために上書きするtmpファイル')
    # 使わない引数は無視
    args, _ = parser.parse_known_args()
    # 実行引数を渡して処理
    main(args.f0, args.feedback)
