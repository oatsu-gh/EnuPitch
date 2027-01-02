#!/usr/bin/env python3
# Copyright (c) 2022-2026 oatsu
"""
ENUNUで合成したf0をUTAUのピッチ曲線としてフィードバックする。

UTAUのGUI上に表示できるピッチ点の密度には限界があるため、
f0の極値・変曲点・ノートの継ぎ目だけをピッチ点として残し、
点と点の間は、元のf0に最も近くなる形状(PBM)の曲線でつなぐ。

f0の周期的な揺れは、UTAUのビブラート(VBR)で再現する。
ピッチ点は、ビブラートを差し引いたなだらかな曲線だけを表す。
"""
from argparse import ArgumentParser
from os.path import dirname, isfile, join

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
# 継ぎ目を探す範囲。ノートの先頭から、ノート長のこの割合だけ進んだところから終わりまで。
SEAM_SEARCH_START = 0.2
# f0がノートの高さを横切らないときに使う。
# 継ぎ目をノートの終わりから1ms早めることを、音高が何[10cent]ずれるのと同等とみなすか
EARLINESS_COST = 0.02
# ピッチ点の間引き。両隣の点を結ぶ直線からのずれが PBY_UNIT_CENT のこの割合以下の点は省く。
# 0より小さくすると間引かない。
THINNING_RATIO = 0.45
# 音高が動き出す位置・落ち着く位置に点を足すときの条件。
# 前後の点の高さから KNEE_MARGIN[cent] 以内にとどまる時間が KNEE_MIN_MS[ms] 以上あるとき。
KNEE_MARGIN = 15
KNEE_MIN_MS = 60
# 前のノートとつなぐ最初の区間の最短の長さ [ms]
# 編集で音程が変わると、その差は最初の区間だけにかかるので、短すぎると急に動いてしまう。
MIN_TRANSITION_MS = 50
# 休符のあとのノートで、ピッチ曲線を何ms手前から書き始めるか
LEAD_MS = 50

# フィッティングで、ピッチ点を足すかどうかを決める誤差 [cent]。
# 元のf0からこれより離れる区間に点を足す。
REFINE_TOLERANCE = 40
# フィッティングで、ピッチ点の時刻を1回の計算で動かす量の上限 [ms] と、計算の回数
TIME_FIT_MAX_SHIFT = 15
TIME_FIT_ITERATIONS = 2
# ルールベースでピッチ曲線の形状を決めるときのしきい値。
# 区間の中央で、2点の高さの差のうちこの割合を超えて進んでいれば r、
# (1 - この割合)より進んでいなければ j とする。
SHAPE_MIDDLE_RATIO = 0.6
# 区間の 1/4 から 3/4 の間に進む割合がこれを超えるなら S字、超えないなら直線とする。
SHAPE_STEEP_RATIO = 0.6

# ---- ピッチ点の決め方 ----
# 'rule': 決まった手順だけで、ピッチ点・曲線の形状・ビブラートを決める。速い。
# 'fit' : 元のf0との誤差が小さくなるように、時刻・高さ・形状・ビブラートを計算で合わせる。
MODES = ('rule', 'fit')
DEFAULT_MODE = 'fit'
# 実行時の設定を書いたファイルの名前 (enupitch_launcher_with_flet.py が一時フォルダに作る)
MODE_FILE = 'enupitch_pitch_mode.txt'

# ---- ビブラート ----
# ビブラートとみなす揺れの周期 [ms]。64ms = 約16Hz, 250ms = 4Hz。UTAUで指定できるのは 64 から 512
VIBRATO_MIN_PERIOD = 64
VIBRATO_MAX_PERIOD = 250
# 揺れの山と谷の間隔は一定ではないので、半周期ごとの長さにはこの割合までのずれを許す
VIBRATO_PERIOD_TOLERANCE = 0.3
# 揺れが止まってからノートの終わりまでが、周期のこの倍数より長いときは、ビブラートにしない。
# (UTAUのビブラートは、必ずノートの終わりまで続くため)
VIBRATO_MAX_END_GAP = 3.0
# 揺れが何周期以上続いたらビブラートとみなすか
VIBRATO_MIN_CYCLES = 2
# ビブラートとみなす深さ(片側の振幅) [cent]。UTAUで指定できるのは 5 から 200
VIBRATO_MIN_DEPTH = 5
VIBRATO_MAX_DEPTH = 200
# 揺れの大きさが、ほかの山や谷の何倍を超えたら、ビブラートの端とはみなさないか
# (ノートの最初のしゃくりや、次のノートへの移動を、ビブラートに含めないため)
VIBRATO_MAX_SWING_RATIO = 1.8
# 入と出の最短の長さ。周期に対する割合。
# 0にすると、ビブラートの始まりと終わりで音高が不連続に跳ぶことがある。
VIBRATO_MIN_FADE = 0.25
# ルールベースで、揺れの大きさが深さのこの割合に達するまでを「入」、下回ってからを「出」とする
VIBRATO_FULL_RATIO = 0.8
# 揺れのうち、VBRで再現できずに残る割合(二乗和)がこれを超えるなら、ビブラートにしない
VIBRATO_MAX_RESIDUAL = 0.5
# ピッチ点だけで表すときに比べて、元のf0との誤差(RMS)がこれより大きく増えるなら、
# ビブラートにしない [cent]
VIBRATO_MAX_WORSENING = 3
# ビブラートのないノートに書く値。
# プラグインからは、VBRの行を省いたり値を空にしたりしても、元のビブラートが消えない。
NO_VIBRATO = '0,180,0,0,0,0,0,0'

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


def find_seam_time(times, pitch, level, start, end) -> float:
    """ノートの曲線を次のノートの曲線に引き継ぐ時刻を返す。

    継ぎ目では、音高がノート本来の高さちょうどでなければならない。
    そこで、f0がノートの高さを最後に横切る時刻を使う。元のf0を変形せずに済む。
    横切らないときは、ノートの高さに最も近づく時刻(同じくらいなら終わりに近いほう)を使う。
    """
    inside = np.flatnonzero(
        (times >= start + SEAM_SEARCH_START * (end - start)) & (times <= end))
    if len(inside) == 0:
        return (start + end) / 2
    t, gap = times[inside], pitch[inside] - level
    crossings = np.flatnonzero(gap[:-1] * gap[1:] <= 0)
    if len(crossings) > 0:
        i = int(crossings[-1])
        if gap[i] == gap[i + 1]:
            return float(t[i + 1])
        return float(t[i] + (t[i + 1] - t[i]) * gap[i] / (gap[i] - gap[i + 1]))
    return float(t[int(np.argmin(np.abs(gap) + (end - t) * EARLINESS_COST))])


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


def rule_shape(pitch, times, start, end) -> str:
    """2点 (時刻, 音高) をつなぐ曲線の形状を、区間の 1/4, 1/2, 3/4 の位置の音高から決める。

    中央で半分より先に進んでいれば r (はじめが急)、進んでいなければ j (終わりが急)。
    どちらでもなければ、中ほどが急なら S字、そうでなければ直線。
    """
    (t_start, y_start), (t_end, y_end) = start, end
    if y_start == y_end or t_end - t_start < 2 * FRAME_PERIOD:
        return ''
    quarter = (t_end - t_start) / 4
    progress = (np.interp(t_start + quarter * np.arange(1, 4), times, pitch) - y_start) \
        / (y_end - y_start)
    if progress[1] > SHAPE_MIDDLE_RATIO:
        return 'r'
    if progress[1] < 1 - SHAPE_MIDDLE_RATIO:
        return 'j'
    return '' if progress[2] - progress[0] > SHAPE_STEEP_RATIO else 's'


def refine_points(points, pitch, times, min_first=MIN_INTERVAL) -> list:
    """元の音高から大きく外れる区間に、ピッチ点を足す。

    min_first: 最初の点と2番目の点の最小間隔[ms]
    """
    points = list(points)
    limit = REFINE_TOLERANCE / 10
    for _ in range(100):
        worst = None
        for i, (start, end) in enumerate(zip(points[:-1], points[1:])):
            low = start[0] + (min_first if i == 0 else MIN_INTERVAL)
            high = end[0] - MIN_INTERVAL
            inside = np.flatnonzero((times >= start[0]) & (times < end[0]))
            if high < low or len(inside) == 0:
                continue
            x = (times[inside] - start[0]) / (end[0] - start[0])
            error = min(
                (start[1] + (end[1] - start[1]) * func(x) - pitch[inside]
                 for func in PITCH_SHAPES.values()),
                key=lambda e: float(np.sum(e ** 2)))
            k = int(np.argmax(np.abs(error)))
            if abs(error[k]) > limit and (worst is None or abs(error[k]) > worst[0]):
                t = float(np.clip(times[inside[k]], low, high))
                worst = (abs(error[k]), i, (t, round_pitch(np.interp(t, times, pitch))))
        if worst is None:
            break
        points.insert(worst[1] + 1, worst[2])
    return points


def draw_segments(times, points, shapes):
    """1ノートぶんのピッチ点をつないだ曲線を返す。(最初の点から最後の点の手前まで)"""
    result = np.zeros(len(times))
    for (t0, y0), (t1, y1), shape in zip(points[:-1], points[1:], shapes):
        inside = (times >= t0) & (times < t1)
        result[inside] = y0 + (y1 - y0) * PITCH_SHAPES[shape]((times[inside] - t0) / (t1 - t0))
    return result


def fit_times(points, shapes, pitch, times, min_first=MIN_INTERVAL) -> list:
    """ピッチ点の時刻を、元の音高に合うように計算で動かす。(両端の点は動かさない)

    曲線の形状の式は決まっているので、点の時刻を少し動かしたときに曲線がどう変わるかがわかる。
    それを使って、誤差が最も小さくなる動かし方を、連立一次方程式として一度に解く。
    """
    if len(points) < 3:
        return points
    inside = (times >= points[0][0]) & (times < points[-1][0])
    t = times[inside]
    residual = pitch[inside] - draw_segments(t, points, shapes)
    slopes = np.zeros((len(t), len(points) - 2))
    for k in range(1, len(points) - 1):
        later = points[:k] + [(points[k][0] + 1, points[k][1])] + points[k + 1:]
        earlier = points[:k] + [(points[k][0] - 1, points[k][1])] + points[k + 1:]
        slopes[:, k - 1] = (draw_segments(t, later, shapes)
                            - draw_segments(t, earlier, shapes)) / 2
    shifts = np.linalg.lstsq(slopes, residual, rcond=None)[0]
    shifts = np.clip(shifts, -TIME_FIT_MAX_SHIFT, TIME_FIT_MAX_SHIFT)
    result = [points[0]]
    for k in range(1, len(points) - 1):
        # 前後の点との最小間隔を守る。後ろの点もこのあと動くので、そのぶん余裕をみる
        low = result[-1][0] + (min_first if k == 1 else MIN_INTERVAL)
        high = points[k + 1][0] - MIN_INTERVAL \
            - (TIME_FIT_MAX_SHIFT if k + 1 < len(points) - 1 else 0)
        moved = float(np.clip(points[k][0] + shifts[k - 1], low, high)) \
            if high >= low else points[k][0]
        result.append((moved, points[k][1]))
    return result + [points[-1]]


def fit_heights(points, shapes, pitch, times) -> list:
    """ピッチ点の高さを、元の音高に最も合うように計算で決める。(両端の点は動かさない)

    点の時刻と曲線の形状が決まっていれば、曲線は各点の高さの一次式になるので、
    誤差が最も小さくなる高さは、連立一次方程式を解けば求まる。
    """
    if len(points) < 3:
        return points
    inside = (times >= points[0][0]) & (times < points[-1][0])
    t = times[inside]
    weights = np.zeros((len(t), len(points)))
    for k, ((t0, _), (t1, _), shape) in enumerate(zip(points[:-1], points[1:], shapes)):
        part = (t >= t0) & (t < t1)
        ratio = PITCH_SHAPES[shape]((t[part] - t0) / (t1 - t0))
        weights[part, k] = 1 - ratio
        weights[part, k + 1] = ratio
    target = pitch[inside] - weights[:, 0] * points[0][1] - weights[:, -1] * points[-1][1]
    heights = np.linalg.lstsq(weights[:, 1:-1], target, rcond=None)[0]
    return [points[0]] + [(t, round_pitch(y)) for (t, _), y in zip(points[1:-1], heights)] \
        + [points[-1]]


def fit_points(points, pitch, times, min_first=MIN_INTERVAL):
    """ピッチ点の時刻・高さと曲線の形状を、元の音高に合わせる。点と形状のリストを返す。"""
    def shapes_of(points):
        return [choose_shape(pitch, times, p0, p1) for p0, p1 in zip(points[:-1], points[1:])]

    points = refine_points(points, pitch, times, min_first)
    shapes = shapes_of(points)
    for _ in range(TIME_FIT_ITERATIONS):
        points = fit_times(points, shapes, pitch, times, min_first)
        shapes = shapes_of(points)
    points = fit_heights(points, shapes, pitch, times)
    return points, shapes_of(points)


def thin_points(points) -> list:
    """両隣の点を結ぶ直線の近くにあるピッチ点を、ずれの小さいものから順に取り除く。

    上がり続ける(下がり続ける)途中に階段状に並んだ点などが対象になる。
    山や谷の点は、両隣を結ぶ直線から離れているので残る。
    """
    points = list(points)
    limit = THINNING_RATIO * PBY_UNIT_CENT / 10
    while len(points) > 2:
        gaps = [abs(y - np.interp(t, [t0, t1], [y0, y1]))
                for (t0, y0), (t, y), (t1, y1) in zip(points[:-2], points[1:-1], points[2:])]
        i = int(np.argmin(gaps))
        if gaps[i] > limit:
            break
        del points[i + 1]
    return points


def add_knee_points(points, pitch, times, min_first=MIN_INTERVAL) -> list:
    """音高が動き出す位置と、動いたあと落ち着く位置にピッチ点を足す。

    高さの違う2点の間で、音高が長いあいだ片方の高さにとどまっているとき、
    2点をそのままつなぐと、動きがゆっくりになってしまう。
    min_first: 最初の点と2番目の点の最小間隔[ms]
    """
    margin = KNEE_MARGIN / 10
    result = [points[0]]
    for i, (start, end) in enumerate(zip(points[:-1], points[1:])):
        inside = np.flatnonzero((times > start[0]) & (times < end[0]))
        if len(inside) > 0 and start[1] != end[1]:
            low = start[0] + (min_first if i == 0 else MIN_INTERVAL)
            # start の高さから離れる直前のフレームと、end の高さに落ち着く最初のフレーム
            away = np.flatnonzero(np.abs(pitch[inside] - start[1]) > margin)
            apart = np.flatnonzero(np.abs(pitch[inside] - end[1]) > margin)
            leave = times[inside[away[0] - 1]] if len(away) > 0 and away[0] > 0 else None
            settle = times[inside[apart[-1] + 1]] \
                if len(apart) > 0 and apart[-1] + 1 < len(inside) else None
            if leave is not None and leave - start[0] >= KNEE_MIN_MS \
                    and leave >= low and end[0] - leave >= MIN_INTERVAL:
                result.append((float(leave), start[1]))
            if settle is not None and end[0] - settle >= KNEE_MIN_MS and settle >= low \
                    and settle - result[-1][0] >= MIN_INTERVAL:
                result.append((float(settle), end[1]))
        result.append(end)
    return result


def drop_flat_points(points) -> list:
    """同じ高さが3つ以上続くときは途中の点を省く"""
    return [p for i, p in enumerate(points)
            if not (0 < i < len(points) - 1
                    and points[i - 1][1] == p[1] == points[i + 1][1])]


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
    return drop_flat_points(points)


def utau_vibrato(t, length, vbr):
    """UTAU 0.4.19 がビブラートとして音高に足す量[10cent]を返す。(実測による)

    t: ノートの先頭を0とする時刻[ms] (先行発声は関係しない)
    length: ノートの長さ[ms]
    vbr: 長さ[%], 周期[ms], 深さ[cent], 入[%], 出[%], 位相[%], 高さ[%]

    ビブラートがかかるのは、ノートの終わりから 長さ% ぶんだけ。
    入と出は、ビブラートの長さに対する割合で、振幅が直線的に変化する。
    高さは、深さに対する割合で揺れの中心をずらす。これにも入と出がかかる。
    """
    ratio, period, depth, fade_in, fade_out, phase, height = vbr[:7]
    t = np.asarray(t, dtype=float)
    span = length * ratio / 100
    if span <= 0 or period <= 0:
        return np.zeros(len(t))
    tau = t - (length - span)
    wave = np.sin(2 * np.pi * (tau / period - phase / 100)) + height / 100
    return depth / 10 * wave * vibrato_fade(tau, span, fade_in, fade_out)


def vibrato_fade(tau, span, fade_in, fade_out):
    """ビブラートの振幅の変化。tau はビブラートの開始を0とする時刻[ms]"""
    t_in, t_out = span * fade_in / 100, span * fade_out / 100
    fade = np.ones(len(tau))
    rising = tau < t_in
    falling = ~rising & (tau > span - t_out)
    fade[rising] = tau[rising] / max(t_in, 1e-9)
    fade[falling] = (span - tau[falling]) / max(t_out, 1e-9)
    fade[(tau < 0) | (tau >= span)] = 0
    return fade


def significant_extrema(values, min_swing) -> list:
    """極値のうち、隣との音高差が min_swing 以上あるものだけを返す。"""
    extrema = find_extrema(values)
    while len(extrema) >= 2:
        swings = np.abs(np.diff(values[extrema]))
        k = int(np.argmin(swings))
        if swings[k] >= min_swing:
            break
        # 山と谷が交互に並ぶように、小さな山と谷を組で取り除く
        del extrema[k:k + 2]
    return extrema


def find_oscillation(times, values):
    """ノートの終わり側にある周期的な揺れを探す。

    ノートの前半の揺れや、周期のそろわない揺れは対象にしない。(ピッチ点で表す)
    揺れの成分(揺れていないところは0)、その信頼度(0か1)、
    揺れの (開始時刻, 終了時刻, 周期)、その揺れの山と谷の (時刻, 音高) を返す。
    揺れがなければ None を返す。
    """
    if len(values) < 5:
        return None
    padded = np.pad(values, 2, mode='edge')
    smooth = np.convolve(padded, np.array([1, 4, 6, 4, 1]) / 16, mode='valid')
    extrema = significant_extrema(smooth, VIBRATO_MIN_DEPTH / 10)
    if len(extrema) <= 2 * VIBRATO_MIN_CYCLES:
        return None
    t_ext, y_ext = times[extrema], smooth[extrema]
    halves, swings = np.diff(t_ext), np.abs(np.diff(y_ext))
    shortest = VIBRATO_MIN_PERIOD / 2 * (1 - VIBRATO_PERIOD_TOLERANCE)
    longest = VIBRATO_MAX_PERIOD / 2 * (1 + VIBRATO_PERIOD_TOLERANCE)
    # UTAUのビブラートはノートの終わりまで続くので、ノートの終わりに近い揺れから順に調べる。
    # 終わりの山(谷)から前へたどり、半周期と揺れの大きさがそろっている範囲をビブラートとする。
    runs = []
    for last in range(len(halves), 2 * VIBRATO_MIN_CYCLES - 1, -1):
        first = last
        while first > 0:
            ref_half = np.median(halves[first - 1:last]) if first < last else halves[last - 1]
            ref_swing = np.median(swings[first - 1:last]) if first < last else swings[last - 1]
            if not shortest <= halves[first - 1] <= longest \
                    or abs(halves[first - 1] - ref_half) > VIBRATO_PERIOD_TOLERANCE * ref_half \
                    or swings[first - 1] > VIBRATO_MAX_SWING_RATIO * ref_swing:
                break
            first -= 1
        if last - first >= 2 * VIBRATO_MIN_CYCLES:
            period = 2 * (t_ext[last] - t_ext[first]) / (last - first)
            # 揺れがノートの終わりよりずっと手前で止まるなら、ビブラートにはしない
            if times[-1] - t_ext[last] <= VIBRATO_MAX_END_GAP * period:
                runs.append((first, last))
            break
    if not runs:
        return None
    oscillation, weight = np.zeros(len(values)), np.ones(len(values))
    for first, last in runs:
        t_run, y_run = t_ext[first:last + 1], y_ext[first:last + 1]
        # 揺れの中心: 極値と、その両隣の極値の平均との中点
        neighbor = np.concatenate(
            [y_run[1:2], (y_run[:-2] + y_run[2:]) / 2, y_run[-2:-1]])
        center = np.interp(times, t_run, (y_run + neighbor) / 2)
        quarter = (t_run[-1] - t_run[0]) / (last - first) / 2
        inside = (times >= t_run[0]) & (times <= t_run[-1])
        oscillation[inside] = (values - center)[inside]
        # 最初と最後の極値の外側は、揺れの中心がわからないので、合わせる対象にしない
        weight[(times >= t_run[0] - quarter) & (times <= t_run[-1] + quarter) & ~inside] = 0
    first, last = runs[0]
    period = 2 * (t_ext[last] - t_ext[first]) / (last - first)
    # 揺れが安定するまでの、周期や大きさがそろわない部分。ここにも同じビブラートをかける。
    onset = first
    ref_swing = np.median(swings[first:last])
    while onset > 0 and shortest <= halves[onset - 1] <= longest \
            and swings[onset - 1] <= VIBRATO_MAX_SWING_RATIO * ref_swing:
        onset -= 1
    return oscillation, weight, (float(t_ext[onset]), float(t_ext[last]), float(period)), \
        (t_ext[first:last + 1], y_ext[first:last + 1]), \
        (t_ext[onset:last + 1], y_ext[onset:last + 1])


def fit_vibrato(times, values, start, end):
    """ノート1つぶんの音高に最もよく合うVBRの値を返す。合わなければ None を返す。

    times, values: ノートの範囲の時刻[ms]と音高[10cent]
    start, end: ノートの開始時刻と終了時刻[ms]
    """
    length = end - start
    found = find_oscillation(times, values) \
        if length >= VIBRATO_MIN_CYCLES * VIBRATO_MIN_PERIOD else None
    if found is None:
        return None
    oscillation, weight, (t_onset, _, period), (t_stable, _), _ = found
    t_first = float(t_stable[0])
    t_note = times - start
    energy = float(np.sum(oscillation ** 2))

    def solve(ratio, period, fade_in, fade_out):
        """長さ・周期・入・出を決めたときの、最適な振幅と位相、そのときの残差を返す。"""
        span = length * ratio / 100
        tau = t_note - (length - span)
        fade = vibrato_fade(tau, span, fade_in, fade_out)
        angle = 2 * np.pi * tau / period
        basis = weight * np.stack([fade * np.sin(angle), fade * np.cos(angle)])
        gram = basis @ basis.T
        if abs(np.linalg.det(gram)) < 1e-9:
            return energy, 0.0, 0.0
        a, b = np.linalg.solve(gram, basis @ oscillation)
        return float(np.sum((oscillation - a * basis[0] - b * basis[1]) ** 2)), a, b

    # ビブラートは、最初の山か谷の半周期前より早くは始めない
    longest = min(100, int(100 * (end - t_first + period / 2) / length))

    def clip(params):
        ratio, period, fade_in, fade_out = params
        ratio = min(max(ratio, 1), longest)
        period = min(max(period, VIBRATO_MIN_PERIOD), VIBRATO_MAX_PERIOD)
        shortest = min(50, int(np.ceil(
            100 * VIBRATO_MIN_FADE * period / (length * ratio / 100))))
        fade_in = min(max(fade_in, shortest), 100 - shortest)
        return ratio, period, fade_in, min(max(fade_out, shortest), 100 - fade_in)

    # UTAUでは整数しか指定できないので、整数の範囲で探す。
    # まず粗く全体を調べてから、1つずつ値を動かして、残差が小さくなるほうへ進む。
    period = round(period)
    briefest = min(longest, 100 * VIBRATO_MIN_CYCLES * VIBRATO_MIN_PERIOD / length)
    best, best_error = None, np.inf
    for ratio in np.unique(np.round(np.linspace(briefest, longest, 20))):
        for fade_in in (0, 15, 30, 50, 75):
            for fade_out in (0, 15, 30, 50):
                params = clip((int(ratio), period, fade_in, fade_out))
                error = solve(*params)[0]
                if error < best_error:
                    best, best_error = params, error
    improved = True
    while improved:
        improved = False
        for step in (8, 4, 2, 1):
            for k in range(4):
                for delta in (-step, step):
                    params = list(best)
                    params[k] += delta
                    params = clip(params)
                    error = solve(*params)[0]
                    if error < best_error - 1e-9:
                        best, best_error, improved = params, error, True
    ratio, period, fade_in, fade_out = best
    _, a, b = solve(*best)
    depth = round(float(np.hypot(a, b)) * 10)
    phase = round(float(np.arctan2(-b, a)) / (2 * np.pi) * 100)
    if not VIBRATO_MIN_DEPTH <= depth <= VIBRATO_MAX_DEPTH \
            or length * ratio / 100 < VIBRATO_MIN_CYCLES * period:
        return None
    vbr = [ratio, period, depth, fade_in, fade_out, phase, 0]
    residual = weight * (oscillation - utau_vibrato(t_note, length, vbr))
    if float(np.sum(residual ** 2)) > VIBRATO_MAX_RESIDUAL * energy:
        return None
    # VBRの「高さ」は常に0にする。(UTAUの編集画面では負の値の符号が表示されず、紛らわしいため)
    return extend_vibrato(vbr, length, end - t_onset)


def extend_vibrato(vbr, length, span_wanted):
    """ビブラートの始まりを、揺れが安定する前の部分まで早める。

    安定した部分の波形(周期・位相・深さ、深くなりきる時刻、浅くなり始める時刻)は変えない。
    span_wanted: 揺れ始めからノートの終わりまでの長さ[ms]
    """
    ratio, period, depth, fade_in, fade_out, phase, height = vbr[:7]
    span = length * ratio / 100
    new_ratio = min(100, max(ratio, round(100 * (span_wanted + period / 4) / length)))
    new_span = length * new_ratio / 100
    extension = new_span - span
    if extension <= 0:
        return vbr
    new_out = max(1, round(fade_out * span / new_span))
    new_in = min(round(100 * (span * fade_in / 100 + extension) / new_span), 100 - new_out)
    return [new_ratio, period, depth, new_in, new_out,
            round(phase + 100 * extension / period), height]


def rule_vibrato(times, values, start, end):
    """ノート1つぶんの音高の揺れから、決まった手順でVBRの値を決める。揺れがなければ None。

    周期: 山と谷の間隔の平均の2倍
    深さ: 隣り合う山と谷の高さの差の半分。大きいほうから数えて1/4の位置の値
    長さ: 最初の山(谷)の1/4周期前から、ノートの終わりまで
    入・出: 揺れが深さの VIBRATO_FULL_RATIO 倍に達するまでと、それを下回ってから
    位相: 山と谷の時刻に合わせる
    """
    length = end - start
    found = find_oscillation(times, values) \
        if length >= VIBRATO_MIN_CYCLES * VIBRATO_MIN_PERIOD else None
    if found is None:
        return None
    _, _, (t_onset, _, period), (t_stable, y_stable), (t_ext, y_ext) = found
    period = min(max(round(period), VIBRATO_MIN_PERIOD), VIBRATO_MAX_PERIOD)
    # 周期・深さ・位相は、揺れが安定した部分から決める。
    # 揺れ始めてから安定するまでの部分にも、同じビブラートをかける。
    depth = round(float(np.percentile(np.abs(np.diff(y_stable)) / 2, 75)) * 10)
    swings = np.abs(np.diff(y_ext)) / 2
    begin = max(start, t_onset - period / 4)
    span = end - begin
    ratio = min(100, max(1, round(100 * span / length)))
    span = length * ratio / 100
    begin = end - span
    if not VIBRATO_MIN_DEPTH <= depth <= VIBRATO_MAX_DEPTH \
            or span < VIBRATO_MIN_CYCLES * period:
        return None
    # 揺れが十分に大きい範囲。その手前が「入」、後ろが「出」
    full = np.flatnonzero(swings >= VIBRATO_FULL_RATIO * depth / 10)
    t_full_start = t_ext[full[0]] if full[0] > 0 else begin
    t_full_end = t_ext[full[-1] + 1]
    shortest = min(50, int(np.ceil(100 * VIBRATO_MIN_FADE * period / span)))
    fade_in = min(max(round(100 * (t_full_start - begin) / span), shortest), 100 - shortest)
    fade_out = min(max(round(100 * (end - t_full_end) / span), shortest), 100 - fade_in)
    # 山は sin の位相が 1/4、谷は 3/4 のところにくる
    first = 0.25 if y_stable[0] > y_stable[1] else 0.75
    turns = (t_stable - begin) / period - first - np.arange(len(t_stable)) / 2
    # 位相は周期的なので、平均する前に最初の値の近くにそろえる
    turns = turns[0] + (turns - turns[0] + 0.5) % 1 - 0.5
    phase = round(float(np.mean(turns)) * 100)
    return [ratio, period, depth, fade_in, fade_out, phase, 0]


def is_rest(note) -> bool:
    """休符かどうか"""
    return 'R' in note.lyric or note.lyric.strip(' 　') in ('', '-')


def clear_pitch(note):
    """休符のピッチをなくす。"""
    note['PBS'] = '0;0'
    note['PBW'] = '40'
    note['PBY'] = '0'
    note['PBM'] = ''
    write_vibrato(note, None)


def write_vibrato(note, vbr):
    """ノートにビブラートを登録する。vbr が None のときは、ビブラートをなくす。"""
    if vbr is not None:
        values = [int(x) for x in vbr[:7]]
        # 位相は周期的なので、0〜99に直しても同じ波形になる。
        # (UTAUの編集画面は負の値の符号を表示しないので、負の値を避ける)
        values[5] %= 100
        note['VBR'] = ','.join(str(x) for x in values + [0])
    elif note.get('VBR'):
        note['VBR'] = NO_VIBRATO


def vibrato_center(grid, curve, start, length, vbr):
    """ビブラートのかかる範囲の音高を、揺れの中心をなぞるなめらかな曲線に置きかえる。

    curve: ビブラートを差し引いたあとの音高
    ピッチ点は歌い回し(音高の大きな流れ)を表すために使い、
    ビブラートに乗らない細かい揺れまでは追いかけない。
    ビブラートが浅い「入」と「出」の部分では、なめらかにする度合いを弱める。
    """
    ratio, period, _, fade_in, fade_out = vbr[:5]
    span = length * ratio / 100
    width = max(3, int(round(2 * period / FRAME_PERIOD)) | 1)
    window = np.hanning(width + 2)[1:-1]
    smooth = np.convolve(np.pad(curve, width // 2, mode='edge'),
                         window / window.sum(), mode='valid')
    amount = vibrato_fade(grid - start - (length - span), span, fade_in, fade_out)
    return curve + amount * (smooth - curve)


def note_level(note) -> float:
    """ノートの高さをA4を0とする[10cent]で返す。UTAUの音階番号69がA4。"""
    return 10.0 * (note.notenum - 69)


def write_phrase(notes, start, pitch, times, lead, previous_level=None, mode=None):
    """休符を挟まずに続くノートにピッチ点を登録する。

    UTAUは、前のノートのピッチに、次のノートのピッチ曲線を差分として足す。
    そこで、f0が前のノートの高さを最後に横切るところで前のノートの曲線を0に戻して終え、
    同じ時刻から次のノートの曲線を書き始める。
    こうすると、ノートの長さや高さをあとから変えても、段差ができない。

    周期的な揺れはノートごとにビブラートとして登録し、
    ピッチ点は、ビブラートを差し引いた曲線に合わせて置く。

    start: 最初のノートの開始時刻[ms]
    lead: 最初のノートの曲線を何ms手前から書き始めるか
    previous_level: 選択範囲の直前に歌詞のあるノートがあるとき、その高さ
    mode: ピッチ点の決め方。'rule' か 'fit'
    """
    fit = check_mode(mode) == 'fit'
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

    lengths = np.diff(borders)
    vibratos = []
    for t0, t1 in zip(borders[:-1], borders[1:]):
        inside = (grid >= t0) & (grid <= t1)
        vibratos.append((fit_vibrato if fit else rule_vibrato)(
            grid[inside], curve[inside], t0, t1))

    def plan(vibratos):
        """ビブラートを差し引いた曲線にピッチ点を置き、ノートごとの誤差も返す。"""
        wave = np.zeros(len(grid))
        for vbr, t0, length in zip(vibratos, borders[:-1], lengths):
            if vbr is not None:
                wave += utau_vibrato(grid - t0, length, vbr)
        target = curve - wave
        for vbr, t0, length in zip(vibratos, borders[:-1], lengths):
            if vbr is not None:
                target = vibrato_center(grid, target, t0, length, vbr)
        points, shapes = place_points(
            grid, target, borders, levels, first_anchor, previous_level is not None, fit)
        error = draw_points(grid, points, shapes) + wave - curve
        # 極端に短いノートには、f0のフレームが1つも入らないことがある
        errors = [float(np.mean(np.append(error[(grid >= t0) & (grid <= t1)], 0) ** 2))
                  for t0, t1 in zip(borders[:-1], borders[1:])]
        return points, shapes, errors

    if not fit:
        points, shapes, _ = plan(vibratos)
    else:
        points, shapes, errors = plan([None] * len(notes))
    if fit and any(vbr is not None for vbr in vibratos):
        # ビブラートにすると元のf0から遠ざかるノートは、ピッチ点だけで表す
        worse = np.sqrt(plan(vibratos)[2]) > np.sqrt(errors) + VIBRATO_MAX_WORSENING / 10
        vibratos = [None if bad else vbr for vbr, bad in zip(vibratos, worse)]
        points, shapes, _ = plan(vibratos)

    for i, note in enumerate(notes):
        # 前のノートとつながっているか
        joined = i > 0 or previous_level is not None
        offsets = [round(t - borders[i]) for t, _ in points[i]]
        heights = [y - levels[i] for _, y in points[i]]
        # 前のノートとつながるとき、最初の点は必ず前のノートの高さになる(値は無視される)
        note.pbs = [offsets[0], 0 if joined else heights[0]]
        note.pbw = [t1 - t0 for t0, t1 in zip(offsets[:-1], offsets[1:])]
        note.pby = heights[1:]
        note.pbm = shapes[i]
        write_vibrato(note, vibratos[i])


def place_points(grid, curve, borders, levels, first_anchor, joined, fit=False):
    """曲線を表すピッチ点を選ぶ。

    ノートごとの、点 (時刻, 音高) のリストと、点の間の曲線の形状のリストを返す。
    joined: 最初のノートが、その前のノートとつながっているか
    fit: 点の時刻・高さと曲線の形状を、元の音高に合わせて計算するか
    """
    # ノートの曲線どうしの継ぎ目。必ずノート本来の高さを通るようにする。
    anchors = first_anchor + [
        (find_seam_time(grid, curve, level, t0, t1), level)
        for level, t0, t1 in zip(levels[:-1], borders[:-2], borders[1:-1])]
    anchors.append((float(borders[-1]), levels[-1]))
    curve = fit_to_anchors(grid, curve, anchors)

    extrema = find_extrema(curve)
    inflections = snap_inflections(curve, extrema, find_inflections(curve, extrema))
    candidates = [(float(grid[i]), round_pitch(curve[i])) for i in extrema]
    candidates += [(float(grid[0] + i * FRAME_PERIOD), y) for i, y in inflections]

    all_points, all_shapes = [], []
    for i in range(len(levels)):
        points = select_points(
            anchors[i], anchors[i + 1],
            [p for p in candidates
             if not (joined or i > 0) or p[0] >= anchors[i][0] + MIN_TRANSITION_MS])
        points = thin_points(points)
        min_first = MIN_TRANSITION_MS if joined or i > 0 else MIN_INTERVAL
        points = drop_flat_points(add_knee_points(points, curve, grid, min_first))
        if fit:
            points, shapes = fit_points(points, curve, grid, min_first)
        else:
            shapes = [rule_shape(curve, grid, p0, p1)
                      for p0, p1 in zip(points[:-1], points[1:])]
        all_points.append(points)
        all_shapes.append(shapes)
    return all_points, all_shapes


def draw_points(grid, all_points, all_shapes):
    """ピッチ点をつないだ曲線を返す。"""
    result = np.full(len(grid), all_points[0][0][1], dtype=float)
    for points, shapes in zip(all_points, all_shapes):
        for (t0, y0), (t1, y1), shape in zip(points[:-1], points[1:], shapes):
            inside = (grid >= t0) & (grid < t1)
            result[inside] = y0 + (y1 - y0) * PITCH_SHAPES[shape](
                (grid[inside] - t0) / (t1 - t0))
        result[grid >= points[-1][0]] = points[-1][1]
    return result


def check_mode(mode) -> str:
    """ピッチ点の決め方の名前を確かめて返す。None のときは既定値を返す。"""
    mode = DEFAULT_MODE if mode is None else str(mode).strip().lower()
    if mode not in MODES:
        raise ValueError(f'ピッチ点の決め方は {MODES} のどれかで指定してください。({mode})')
    return mode


def read_mode(path_ust) -> str:
    """実行時に選ばれたピッチ点の決め方を、一時フォルダの設定ファイルから読む。"""
    path = join(dirname(path_ust), MODE_FILE) if path_ust else ''
    if not isfile(path):
        return DEFAULT_MODE
    with open(path, encoding='utf-8') as f:
        return check_mode(f.read())


def write_pitch(ust, pitch, times, mode=None):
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
        write_phrase(notes[i:end], borders[i], pitch, times, lead, previous_level, mode)
        i = end


def main(path_f0, path_plugin, mode=None):
    """f0をUTAUのピッチに変換して、プラグイン用一時ファイルを上書きする。

    mode: ピッチ点の決め方。'rule' (ルールベース) か 'fit' (フィッティング)
    """
    mode = check_mode(mode)
    ust = utaupy.utauplugin.load(path_plugin)
    pitch, times = load_f0(path_f0)
    print(f'各ノートにピッチ点を登録します。(mode: {mode})')
    write_pitch(ust, pitch, times, mode)
    print('TMPファイルを上書きします。')
    ust.write(path_plugin)
    print('完了しました。')


if __name__ == '__main__':
    print('f0_feedbacker.py (2027-01-01) ---------------------------')
    parser = ArgumentParser()
    parser.add_argument('--f0', help='f0.csvのパス')
    parser.add_argument('--feedback', help='UTAUにフィードバックするために上書きするtmpファイル')
    parser.add_argument('--ust', help='一時フォルダにあるUSTファイルのパス')
    parser.add_argument('--mode', choices=MODES, help='ピッチ点の決め方 (指定しなければ画面で選んだもの)')
    # 使わない引数は無視
    args, _ = parser.parse_known_args()
    # 実行引数を渡して処理
    main(args.f0, args.feedback, args.mode or read_mode(args.ust))
