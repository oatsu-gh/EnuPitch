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
# ピッチ点を間引くときに許す誤差 [cent]
# ある点をなくしても、その前後の区間の誤差(RMS)がこれ以下ならなくす。0にすると間引かない。
THINNING_TOLERANCE = 15
# 前のノートとつなぐ最初の区間の最短の長さ [ms]
# 編集で音程が変わると、その差は最初の区間だけにかかるので、短すぎると急に動いてしまう。
MIN_TRANSITION_MS = 50
# 休符のあとのノートで、ピッチ曲線を何ms手前から書き始めるか
LEAD_MS = 50

# ---- ビブラート ----
# ビブラートとみなす揺れの周期 [ms]。125ms = 8Hz, 250ms = 4Hz
VIBRATO_MIN_PERIOD = 125
VIBRATO_MAX_PERIOD = 250
# 揺れの山と谷の間隔は一定ではないので、半周期ごとの長さにはこの割合までのずれを許す
VIBRATO_PERIOD_TOLERANCE = 0.3
# 揺れが何周期以上続いたらビブラートとみなすか
VIBRATO_MIN_CYCLES = 2
# ビブラートとみなす深さ(片側の振幅) [cent]。UTAUで指定できるのは 5 から 200
VIBRATO_MIN_DEPTH = 10
VIBRATO_MAX_DEPTH = 200
# 揺れの大きさが、ほかの山や谷の何倍を超えたら、ビブラートの端とはみなさないか
# (ノートの最初のしゃくりや、次のノートへの移動を、ビブラートに含めないため)
VIBRATO_MAX_SWING_RATIO = 1.8
# 入と出の最短の長さ。周期に対する割合。
# 0にすると、ビブラートの始まりと終わりで音高が不連続に跳ぶことがある。
VIBRATO_MIN_FADE = 0.25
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


def segment_error(pitch, times, start, end):
    """2点を最も合う形状の曲線でつないだときの、元の音高との誤差を返す。

    (二乗誤差の和, 最大の誤差, フレーム数) を返す。
    """
    inside = (times >= start[0]) & (times < end[0])
    if not np.any(inside):
        return 0.0, 0.0, 0
    x = (times[inside] - start[0]) / (end[0] - start[0])
    errors = [start[1] + (end[1] - start[1]) * func(x) - pitch[inside]
              for func in PITCH_SHAPES.values()]
    best = min(errors, key=lambda e: float(np.sum(e ** 2)))
    return float(np.sum(best ** 2)), float(np.max(np.abs(best))), int(np.sum(inside))


def refine_points(points, pitch, times, tolerance, min_first=MIN_INTERVAL) -> list:
    """元の音高から大きく外れる区間に、ピッチ点を足す。

    音高が動いたあと落ち着く位置のように、極値でも変曲点でもないが必要な点を補う。
    min_first: 最初の点と2番目の点の最小間隔[ms]
    """
    points = list(points)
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
            if abs(error[k]) > 2.5 * tolerance and (worst is None or abs(error[k]) > worst[0]):
                t = float(np.clip(times[inside[k]], low, high))
                worst = (abs(error[k]), i, (t, round_pitch(np.interp(t, times, pitch))))
        if worst is None:
            break
        points.insert(worst[1] + 1, worst[2])
    return points


def thin_points(points, pitch, times, tolerance) -> list:
    """なくしても曲線がほとんど変わらないピッチ点を、影響の小さいものから順に取り除く。

    両隣の点をつなぎ直した区間の、元の音高との誤差(RMS)が tolerance[10cent] 以下であること。
    鋭い山や谷を消さないように、最大の誤差にも上限を設ける。
    """
    points = list(points)
    while len(points) > 2:
        removable = []
        for i in range(1, len(points) - 1):
            total, worst, count = segment_error(pitch, times, points[i - 1], points[i + 1])
            if count > 0 and np.sqrt(total / count) <= tolerance \
                    and worst <= 2.5 * tolerance:
                removable.append((total / count, i))
        if not removable:
            break
        del points[min(removable)[1]]
    return points


def adjust_points(points, pitch, times, min_first=MIN_INTERVAL):
    """両端以外のピッチ点の高さと時刻を、元の音高との誤差が減るように少しだけ動かす。

    点が少ないときは、単純に丸めた高さより1段上か下のほうが、曲線全体はよく合うことがある。
    (動かしたあとの点のリスト, 動かしたかどうか) を返す。
    """
    points, changed = list(points), False
    unit = PBY_UNIT_CENT / 10
    for i in range(1, len(points) - 1):
        best = None
        for dy in (-unit, 0, unit):
            for dt in (-2 * FRAME_PERIOD, -FRAME_PERIOD, 0, FRAME_PERIOD, 2 * FRAME_PERIOD):
                point = (points[i][0] + dt, points[i][1] + dy)
                if point[0] - points[i - 1][0] < (min_first if i == 1 else MIN_INTERVAL) \
                        or points[i + 1][0] - point[0] < MIN_INTERVAL:
                    continue
                error = segment_error(pitch, times, points[i - 1], point)[0] \
                    + segment_error(pitch, times, point, points[i + 1])[0]
                if best is None or error < best[0] - 1e-9:
                    best = (error, point)
        if best is not None and best[1] != points[i]:
            points[i], changed = best[1], True
    return points, changed


def drop_flat_points(points) -> list:
    """同じ高さが3つ以上続くときは途中の点を省く"""
    return [p for i, p in enumerate(points)
            if not (0 < i < len(points) - 1
                    and points[i - 1][1] == p[1] == points[i + 1][1])]


def simplify_points(points, pitch, times, min_first=MIN_INTERVAL) -> list:
    """ピッチ点を、元の音高との誤差を見ながら足したり間引いたりする。"""
    tolerance = THINNING_TOLERANCE / 10
    if tolerance <= 0:
        return points
    points = refine_points(points, pitch, times, tolerance, min_first)
    for _ in range(4):
        points = thin_points(points, pitch, times, tolerance)
        points, changed = adjust_points(points, pitch, times, min_first)
        points = drop_flat_points(points)
        if not changed:
            break
    return thin_points(points, pitch, times, tolerance)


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
    """周期的な揺れを探す。

    揺れの成分(揺れていないところは0)、その信頼度(0か1)、
    最も長く続く揺れの (開始時刻, 終了時刻, 周期) を返す。揺れがなければ None を返す。
    """
    if len(values) < 5:
        return None
    padded = np.pad(values, 2, mode='edge')
    smooth = np.convolve(padded, np.array([1, 4, 6, 4, 1]) / 16, mode='valid')
    extrema = significant_extrema(smooth, VIBRATO_MIN_DEPTH / 10)
    if len(extrema) <= 2 * VIBRATO_MIN_CYCLES:
        return None
    t_ext, y_ext = times[extrema], smooth[extrema]
    shortest = VIBRATO_MIN_PERIOD / 2 * (1 - VIBRATO_PERIOD_TOLERANCE)
    longest = VIBRATO_MAX_PERIOD / 2 * (1 + VIBRATO_PERIOD_TOLERANCE)
    regular = (np.diff(t_ext) >= shortest) & (np.diff(t_ext) <= longest)
    # 半周期が VIBRATO_MIN_CYCLES * 2 個以上続くところを探す
    runs, first = [], None
    for k, ok in enumerate(list(regular) + [False]):
        if ok and first is None:
            first = k
        elif not ok and first is not None:
            last = k
            # 端の揺れだけが飛び抜けて大きいときは、ビブラートに含めない
            swings = np.abs(np.diff(y_ext))
            while last - first >= 2 and swings[first] \
                    > VIBRATO_MAX_SWING_RATIO * np.median(swings[first:last]):
                first += 1
            while last - first >= 2 and swings[last - 1] \
                    > VIBRATO_MAX_SWING_RATIO * np.median(swings[first:last]):
                last -= 1
            if last - first >= 2 * VIBRATO_MIN_CYCLES:
                runs.append((first, last))
            first = None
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
    first, last = max(runs, key=lambda run: t_ext[run[1]] - t_ext[run[0]])
    period = 2 * (t_ext[last] - t_ext[first]) / (last - first)
    return oscillation, weight, (float(t_ext[first]), float(t_ext[last]), float(period))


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
    oscillation, weight, (t_first, t_last, period) = found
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
    return vbr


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


def note_level(note) -> float:
    """ノートの高さをA4を0とする[10cent]で返す。UTAUの音階番号69がA4。"""
    return 10.0 * (note.notenum - 69)


def write_phrase(notes, start, pitch, times, lead, previous_level=None):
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

    lengths = np.diff(borders)
    vibratos = []
    for t0, t1 in zip(borders[:-1], borders[1:]):
        inside = (grid >= t0) & (grid <= t1)
        vibratos.append(fit_vibrato(grid[inside], curve[inside], t0, t1))

    def plan(vibratos):
        """ビブラートを差し引いた曲線にピッチ点を置き、ノートごとの誤差も返す。"""
        wave = np.zeros(len(grid))
        for vbr, t0, length in zip(vibratos, borders[:-1], lengths):
            if vbr is not None:
                wave += utau_vibrato(grid - t0, length, vbr)
        points, shapes = place_points(
            grid, curve - wave, borders, levels, first_anchor, previous_level is not None)
        error = draw_points(grid, points, shapes) + wave - curve
        # 極端に短いノートには、f0のフレームが1つも入らないことがある
        errors = [float(np.mean(np.append(error[(grid >= t0) & (grid <= t1)], 0) ** 2))
                  for t0, t1 in zip(borders[:-1], borders[1:])]
        return points, shapes, errors

    points, shapes, errors = plan([None] * len(notes))
    if any(vbr is not None for vbr in vibratos):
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


def place_points(grid, curve, borders, levels, first_anchor, joined):
    """曲線を表すピッチ点を選ぶ。

    ノートごとの、点 (時刻, 音高) のリストと、点の間の曲線の形状のリストを返す。
    joined: 最初のノートが、その前のノートとつながっているか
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
        points = simplify_points(
            points, curve, grid, MIN_TRANSITION_MS if joined or i > 0 else MIN_INTERVAL)
        all_points.append(points)
        all_shapes.append([choose_shape(curve, grid, p0, p1)
                           for p0, p1 in zip(points[:-1], points[1:])])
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
    print('f0_feedbacker.py (2027-01-01) ---------------------------')
    parser = ArgumentParser()
    parser.add_argument('--f0', help='f0.csvのパス')
    parser.add_argument('--feedback', help='UTAUにフィードバックするために上書きするtmpファイル')
    # 使わない引数は無視
    args, _ = parser.parse_known_args()
    # 実行引数を渡して処理
    main(args.f0, args.feedback)
