#!/usr/bin/env python3
# Copyright (c) 2022-2026 oatsu
"""
ENUNUで合成したf0をUTAUのピッチ曲線としてフィードバックする。

UTAUのGUI上に表示できるピッチ点の密度には限界があるため、
f0の極値・変曲点・ノートの継ぎ目だけをピッチ点として残し、
点と点の間は、元のf0に最も近くなる形状(PBM)の曲線でつなぐ。
"""
from argparse import ArgumentParser

import numpy as np
import utaupy

FRAME_PERIOD = 5  # ms
# 極値の間の音高差がこれより小さいときは変曲点を追加しない [10cent]
INFLECTION_MIN_HEIGHT = 1.0
# ピッチ点の音高(PBY)を丸める単位 [cent]。50 = 四分音
PBY_UNIT_CENT = 50
# ピッチ点どうしの最小間隔 [ms]
MIN_INTERVAL = 15
# ノートの継ぎ目の前後で、元のf0からのずれをならす範囲 [ms]
BLEND_MS = 80
# 継ぎ目をノートの終わりから1ms早めることを、音高が何[10cent]ずれるのと同等とみなすか
EARLINESS_COST = 0.02
# 前のノートとつなぐ最初の区間の最短の長さ [ms]
# 編集で音程が変わると、その差は最初の区間だけにかかるので、短すぎると急に動いてしまう。
MIN_TRANSITION_MS = 50
# 休符のあとのノートで、ピッチ曲線を何ms手前から書き始めるか
LEAD_MS = 50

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


def snap_inflections(values, extrema, inflections) -> list:
    """変曲点を、近くで音高が PBY_UNIT_CENT の倍数になる位置にずらす。

    高さだけを丸めると曲線がゆがむので、時刻のほうを動かす。
    小数のインデックスと音高の組のリストを返す。
    """
    edges = [0] + list(extrema) + [len(values) - 1]
    result = []
    for i in inflections:
        k = int(np.searchsorted(edges, i))
        start, end = edges[k - 1], edges[k]
        level = round_pitch(values[i])
        # 両隣の極値と同じ高さになってしまうなら不要
        if level in (round_pitch(values[start]), round_pitch(values[end])):
            continue
        section = values[start:end + 1]
        index = np.arange(start, end + 1)
        if section[0] > section[-1]:
            section, index = section[::-1], index[::-1]
        result.append((float(np.interp(level, section, index)), level))
    return result


def round_pitch(value) -> float:
    """音高[10cent]を PBY_UNIT_CENT の倍数に丸める。"""
    return round(float(value) * 10 / PBY_UNIT_CENT) * PBY_UNIT_CENT / 10


def s_curve(x):
    """0から1までなめらかに変化する重み"""
    return PITCH_SHAPES[''](np.clip(x, 0, 1))


def find_stable_time(times, pitch, level, start, end) -> float:
    """ノートの後半のうち、音高が安定してノート本来の高さに近い時刻を返す。

    条件が同じくらいなら、ノートの終わりに近いほうを選ぶ。
    """
    inside = np.flatnonzero((times >= start + 0.4 * (end - start)) & (times < end))
    if len(inside) == 0:
        return (start + end) / 2
    costs = []
    for i in inside:
        around = pitch[max(0, i - 5):i + 6]
        costs.append(abs(pitch[i] - level) + np.ptp(around)
                     + (end - times[i]) * EARLINESS_COST)
    return float(times[inside[int(np.argmin(costs))]])


def fit_to_anchors(times, pitch, anchors):
    """anchors [(時刻, 音高)] を必ず通るように、その周辺の音高をなめらかにずらす。"""
    shift = np.zeros(len(times))
    gaps = [level - float(np.interp(t, times, pitch)) for t, level in anchors]
    t_all = [t for t, _ in anchors]
    # 最初のanchorより前と、最後のanchorより後
    before, after = times < t_all[0], times >= t_all[-1]
    shift[before] = gaps[0] * s_curve(1 - (t_all[0] - times[before]) / BLEND_MS)
    shift[after] = gaps[-1] * s_curve(1 - (times[after] - t_all[-1]) / BLEND_MS)
    for t0, t1, gap0, gap1 in zip(t_all[:-1], t_all[1:], gaps[:-1], gaps[1:]):
        inside = (times >= t0) & (times < t1)
        width = min(BLEND_MS, t1 - t0)
        shift[inside] = (gap0 * s_curve(1 - (times[inside] - t0) / width)
                         + gap1 * s_curve(1 - (t1 - times[inside]) / width))
    return pitch + shift


def repair_pitch_fall(times, pitch, end, level):
    """休符の直前で音程が下がるのを直す。

    最後の極値からノートの高さより低いところまで下がり続けて終わるときは、
    ノートの高さに向かうようにする。
    """
    last = int(np.searchsorted(times, end))
    if pitch[last] >= level:
        return
    extrema = find_extrema(pitch[:last + 1])
    turn = extrema[-1] if extrema else 0
    if pitch[turn] > pitch[last]:
        ratio = s_curve((times[turn:] - times[turn]) / (times[last] - times[turn]))
        pitch[turn:] = pitch[turn] + (level - pitch[turn]) * ratio


def choose_shape(pitch, times, start, end) -> str:
    """2点 (時刻, 音高) をつなぐ曲線の形状のうち、元の音高に最も近いものを返す。"""
    (t_start, y_start), (t_end, y_end) = start, end
    x = np.arange(t_start, t_end, 1.0)
    if len(x) < 2 or y_start == y_end:
        return ''
    target = np.interp(x, times, pitch)
    x = (x - t_start) / (t_end - t_start)
    errors = {
        shape: float(np.sum((y_start + (y_end - y_start) * func(x) - target) ** 2))
        for shape, func in PITCH_SHAPES.items()}
    return min(errors, key=errors.get)


def select_points(first, last, candidates) -> list:
    """両端の点の間に置くピッチ点を選ぶ。点は (時刻, 音高) で表す。

    candidates は優先したい順に並べる。間隔が狭すぎる点は除く。
    """
    points = [first, last]
    for t, y in candidates:
        if first[0] < t < last[0] \
                and all(abs(t - p[0]) >= MIN_INTERVAL for p in points):
            points.append((t, y))
    points.sort()
    # 同じ高さが3つ以上続くときは途中の点を省く
    return [p for i, p in enumerate(points)
            if not (0 < i < len(points) - 1
                    and points[i - 1][1] == p[1] == points[i + 1][1])]


def is_rest(note) -> bool:
    """休符かどうか"""
    return 'R' in note.lyric or note.lyric.strip(' 　') in ('', '-')


def clear_pitch(note):
    """休符のピッチをなくす。"""
    note['PBS'] = '0;0'
    note['PBW'] = '40'
    note['PBY'] = '0'
    note['PBM'] = ''


def note_level(note) -> float:
    """ノートの高さをA4を0とする[10cent]で返す。UTAUの音階番号69がA4。"""
    return 10.0 * (note.notenum - 69)


def write_phrase(notes, start, pitch, times, lead, previous_level=None):
    """休符を挟まずに続くノートにピッチ点を登録する。

    UTAUは、前のノートのピッチに、次のノートのピッチ曲線を差分として足す。
    そこで、前のノートの音高が安定したところで前のノートの曲線を0に戻して終え、
    同じ時刻から次のノートの曲線を書き始める。
    こうすると、ノートの長さや高さをあとから変えても、段差ができない。

    start: 最初のノートの開始時刻[ms]
    lead: 最初のノートの曲線を何ms手前から書き始めるか
    previous_level: 選択範囲の直前に歌詞のあるノートがあるとき、その高さ
    """
    # ノートの境界の時刻。累積で計算するので丸め誤差がたまらない。
    borders = start + np.cumsum([0.0] + [note.length_ms for note in notes])
    levels = [note_level(note) for note in notes]
    grid = np.arange(start - lead, borders[-1] + FRAME_PERIOD, FRAME_PERIOD)
    # 最初のノートより前には意味のあるf0がないので、ノート先頭の高さを延長する
    curve = np.interp(np.maximum(grid, start), times, pitch)

    if previous_level is None:
        first_anchor = [(float(grid[0]), round_pitch(curve[0]))]
    else:
        ratio = s_curve((grid - grid[0]) / (2 * lead))
        curve = previous_level + (curve - previous_level) * ratio
        first_anchor = [(float(grid[0]), previous_level)]
    repair_pitch_fall(grid, curve, borders[-1], levels[-1])

    # ノートの曲線どうしの継ぎ目。必ずノート本来の高さを通るようにする。
    anchors = first_anchor + [
        (find_stable_time(grid, curve, level, t0, t1), level)
        for level, t0, t1 in zip(levels[:-1], borders[:-2], borders[1:-1])]
    anchors.append((float(borders[-1]), levels[-1]))
    curve = fit_to_anchors(grid, curve, anchors)

    extrema = find_extrema(curve)
    inflections = snap_inflections(curve, extrema, find_inflections(curve, extrema))
    candidates = [(float(grid[i]), round_pitch(curve[i])) for i in extrema]
    candidates += [(float(grid[0] + i * FRAME_PERIOD), y) for i, y in inflections]

    for i, note in enumerate(notes):
        # 前のノートとつながっているか
        joined = i > 0 or previous_level is not None
        points = select_points(
            anchors[i], anchors[i + 1],
            [p for p in candidates
             if not joined or p[0] >= anchors[i][0] + MIN_TRANSITION_MS])
        shapes = [choose_shape(curve, grid, p0, p1)
                  for p0, p1 in zip(points[:-1], points[1:])]
        offsets = [round(t - borders[i]) for t, _ in points]
        heights = [y - levels[i] for _, y in points]
        # 前のノートとつながるとき、最初の点は必ず前のノートの高さになる(値は無視される)
        note.pbs = [offsets[0], 0 if joined else heights[0]]
        note.pbw = [t1 - t0 for t0, t1 in zip(offsets[:-1], offsets[1:])]
        note.pby = heights[1:]
        note.pbm = shapes


def write_pitch(ust, pitch, times):
    """曲全体のピッチ点を登録する。"""
    notes = ust.notes
    borders = np.cumsum([0.0] + [note.length_ms for note in notes])
    i = 0
    while i < len(notes):
        if is_rest(notes[i]):
            clear_pitch(notes[i])
            i += 1
            continue
        end = i
        while end < len(notes) and not is_rest(notes[end]):
            end += 1
        previous = notes[i - 1] if i > 0 else ust.previous_note
        previous_level, lead = None, LEAD_MS
        if previous is not None:
            # UTAUは時刻が負でないPBSの高さを無視するので、必ず1ms以上手前から始める
            lead = max(1, min(LEAD_MS, int(previous.length_ms / 2)))
            if not is_rest(previous):
                previous_level = note_level(previous)
        write_phrase(notes[i:end], borders[i], pitch, times, lead, previous_level)
        i = end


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
