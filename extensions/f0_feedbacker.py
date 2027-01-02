#!/usr/bin/env python3
# Copyright (c) 2022-2026 oatsu
"""
ENUNUで合成したf0をUTAUのピッチ曲線としてフィードバックする。

目的はf0を正確になぞることではなく、歌い回しを少ないピッチ点とビブラートで表すこと。

- f0の周期的な揺れは、UTAUのビブラート(VBR)で表す。
- ピッチ点は、ビブラートを除いた曲線について、次の2種類だけを置く。
    1. 音高がほぼ一定にとどまる区間の両端
    2. その外にある山と谷 (折り返し点)
  これより細かい動きは捨てる。どこまで残すかは「表現の細かさ」で決まる。
- ピッチ点の音高は、選んだ単位に丸める。
"""
from argparse import ArgumentParser
from os.path import dirname, isfile, join

import numpy as np
import utaupy

FRAME_PERIOD = 5  # ms
# ピッチ点の音高(PBY)を丸める単位 [cent] の選択肢と初期値。50 = 四分音
PBY_UNITS = (1, 5, 10, 25, 50, 100)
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
# 継ぎ目を探すときの、とどまる区間の音高の幅 [10cent]。
# ノートの高さからのずれがこれ以内のとどまる区間は、その終わりを継ぎ目の候補にする。
SEAM_NEAR = 2.5
# 休符の直前で音程が下がるのを直す範囲の上限 [ms] と、直す対象にする下がり幅の下限 [10cent]
FALL_REPAIR_MS = 200
FALL_REPAIR_MIN = 2.5
# 前のノートとつなぐ最初の区間の最短の長さ [ms]
# 編集で音程が変わると、その差は最初の区間だけにかかるので、短すぎると急に動いてしまう。
MIN_TRANSITION_MS = 50
# 休符のあとのノートで、ピッチ曲線を何ms手前から書き始めるか
LEAD_MS = 50

# ピッチ曲線の形状を決めるときのしきい値。
# 区間の中央で、2点の高さの差のうちこの割合を超えて進んでいれば r、
# (1 - この割合)より進んでいなければ j、どちらでもなければ S字とする。(直線は使わない)
SHAPE_MIDDLE_RATIO = 0.6

# とどまる区間の最短の長さ [ms]。前後の音高の動きの大きさで変える。
# 区間の直前・直後の STAY_MIN_MS の間に STAY_FAST_MOVE [10cent] 以上動いていれば STAY_MIN_MS、
# 動きが小さいほど長くして、最長で STAY_MAX_MS とする。
# (速い動きの途中で止まるのは短くても歌い回し。ゆるやかな動きの途中は、長くとどまらない限り区間にしない)
STAY_MIN_MS = 60
STAY_MAX_MS = 1000
STAY_FAST_MOVE = 10.0

# ---- 表現の細かさ ----
# 歌い回しとして残す動きの最小の大きさ [cent]。
# 前後との差がこれより小さい山と谷は捨て、音高の幅がこれ以内の区間を「とどまる区間」とみなす。
# とどまる区間の高さがノートの高さからこれ以内なら、ノートの高さに合わせる。
DETAIL_LEVELS = {'simple': 50, 'detailed': 25}
DEFAULT_DETAIL = 'detailed'
# 実行時の設定を書いたファイルの名前 (enupitch_launcher_with_flet.py が一時フォルダに作る)
# 中身は「表現の細かさ 丸める単位」(例: detailed 50)
SETTINGS_FILE = 'enupitch_pitch_settings.txt'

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
# 揺れの大きさが深さのこの割合に達するまでを「入」、下回ってからを「出」とする
VIBRATO_FULL_RATIO = 0.8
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


def round_pitch(value, unit=None) -> float:
    """音高[10cent]を unit [cent] の倍数に丸める。"""
    unit = unit or PBY_UNIT_CENT
    return round(float(value) * 10 / unit) * unit / 10


def s_curve(x):
    """0から1までなめらかに変化する重み"""
    return PITCH_SHAPES[''](np.clip(x, 0, 1))


def find_seam_time(times, pitch, level, start, end) -> float:
    """ノートの曲線を次のノートの曲線に引き継ぐ時刻を返す。

    継ぎ目では、音高がノート本来の高さちょうどでなければならない。
    そこで、f0がノートの高さを最後に横切る時刻か、
    ノートの高さの近くにとどまる区間の終わりの、遅いほうを使う。元のf0をほとんど変形せずに済む。
    どちらもないときは、ノートの高さに最も近づく時刻(同じくらいなら終わりに近いほう)を使う。
    """
    inside = np.flatnonzero(
        (times >= start + SEAM_SEARCH_START * (end - start)) & (times <= end))
    if len(inside) == 0:
        return (start + end) / 2
    t, gap = times[inside], pitch[inside] - level
    candidates = []
    crossings = np.flatnonzero(gap[:-1] * gap[1:] <= 0)
    if len(crossings) > 0:
        i = int(crossings[-1])
        candidates.append(float(t[i + 1]) if gap[i] == gap[i + 1] else float(
            t[i] + (t[i + 1] - t[i]) * gap[i] / (gap[i] - gap[i + 1])))
    candidates += [float(t[j]) for i, j in find_stays(t, gap, SEAM_NEAR)
                   if abs(np.median(gap[i:j + 1])) <= SEAM_NEAR]
    if candidates:
        return max(candidates)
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
    ノートの高さに向かうようにする。直すのは終わりの FALL_REPAIR_MS までで、
    下がり幅が小さいときは何もしない。(終わりの高さは、継ぎ目と同じ方法でノートの高さに合う)
    """
    last = int(np.searchsorted(times, end))
    if level - pitch[last] < FALL_REPAIR_MIN:
        return
    extrema = find_extrema(pitch[:last + 1])
    turn = max(extrema[-1] if extrema else 0,
               int(np.searchsorted(times, end - FALL_REPAIR_MS)))
    if turn < last and pitch[turn] > pitch[last]:
        ratio = s_curve((times[turn:] - times[turn]) / (times[last] - times[turn]))
        pitch[turn:] = pitch[turn] + (level - pitch[turn]) * ratio


def rule_shape(pitch, times, start, end) -> str:
    """2点 (時刻, 音高) をつなぐ曲線の形状を、区間の中央の音高から決める。

    中央で半分より先に進んでいれば r (はじめが急)、進んでいなければ j (終わりが急)、
    どちらでもなければ S字。直線は使わない。
    """
    (t_start, y_start), (t_end, y_end) = start, end
    if y_start == y_end or t_end - t_start < 2 * FRAME_PERIOD:
        return ''
    middle = float(np.interp((t_start + t_end) / 2, times, pitch))
    progress = (middle - y_start) / (y_end - y_start)
    if progress > SHAPE_MIDDLE_RATIO:
        return 'r'
    if progress < 1 - SHAPE_MIDDLE_RATIO:
        return 'j'
    return ''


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


def significant_extrema(values, min_swing, with_ends=False) -> list:
    """極値のうち、隣との音高差が min_swing 以上あるものだけを返す。

    with_ends: 両端の値も隣として比べる (両端そのものは返さない)
    """
    extrema = find_extrema(values)
    if with_ends:
        extrema = [0] + extrema + [len(values) - 1]
    while len(extrema) >= 2:
        swings = np.abs(np.diff(values[extrema]))
        k = int(np.argmin(swings))
        if swings[k] >= min_swing:
            break
        # 山と谷が交互に並ぶように、小さな山と谷を組で取り除く (両端は残す)
        first = k + 1 if with_ends and k == 0 else k
        last = k + 1 if with_ends and k + 2 == len(extrema) else k + 2
        if first >= last:
            break
        del extrema[first:last]
    return extrema[1:-1] if with_ends else extrema


def find_oscillation(times, values):
    """ノートの終わり側にある周期的な揺れを探す。

    周期、揺れが安定した部分の山と谷の (時刻, 音高)、
    揺れ始めからの山と谷の (時刻, 音高) を返す。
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
    first, last = runs[0]
    period = 2 * (t_ext[last] - t_ext[first]) / (last - first)
    # 揺れが安定するまでの、周期や大きさがそろわない部分。ここにも同じビブラートをかける。
    onset = first
    ref_swing = np.median(swings[first:last])
    while onset > 0 and shortest <= halves[onset - 1] <= longest \
            and swings[onset - 1] <= VIBRATO_MAX_SWING_RATIO * ref_swing:
        onset -= 1
    return float(period), (t_ext[first:last + 1], y_ext[first:last + 1]), \
        (t_ext[onset:last + 1], y_ext[onset:last + 1])


def rule_vibrato(times, values, start, end):
    """ノート1つぶんの音高の揺れからVBRの値を決める。揺れがなければ None。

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
    period, (t_stable, y_stable), (t_ext, y_ext) = found
    t_onset = t_ext[0]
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


def write_phrase(notes, start, pitch, times, lead, previous_level=None, min_move=None,
                 unit=None):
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
    min_move: 歌い回しとして残す動きの最小の大きさ[10cent]
    unit: ピッチ点の音高を丸める単位[cent]
    """
    if min_move is None:
        min_move = DETAIL_LEVELS[DEFAULT_DETAIL] / 10
    # ノートの境界の時刻。累積で計算するので丸め誤差がたまらない。
    borders = start + np.cumsum([0.0] + [note.length_ms for note in notes])
    levels = [note_level(note) for note in notes]
    grid = np.arange(start - lead, borders[-1] + FRAME_PERIOD, FRAME_PERIOD)
    # 最初のノートより前には意味のあるf0がないので、ノート先頭の高さを延長する
    curve = np.interp(np.maximum(grid, start), times, pitch)

    if previous_level is None:
        first_anchor = [(float(grid[0]), round_pitch(curve[0], unit))]
    else:
        ratio = s_curve((grid - grid[0]) / (2 * lead))
        curve = previous_level + (curve - previous_level) * ratio
        first_anchor = [(float(grid[0]), previous_level)]
    repair_pitch_fall(grid, curve, borders[-1], levels[-1])

    # 周期的な揺れはビブラートにし、ピッチ点は揺れの中心をなぞる曲線に置く
    target = curve.copy()
    vibratos = []
    for t0, t1 in zip(borders[:-1], borders[1:]):
        inside = (grid >= t0) & (grid <= t1)
        vbr = rule_vibrato(grid[inside], curve[inside], t0, t1)
        vibratos.append(vbr)
        if vbr is not None:
            target -= utau_vibrato(grid - t0, t1 - t0, vbr)
            target = vibrato_center(grid, target, t0, t1 - t0, vbr)
    points, shapes = place_points(
        grid, target, borders, levels, first_anchor, previous_level is not None, min_move, unit)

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


def find_stays(times, pitch, width) -> list:
    """音高がほぼ一定にとどまる区間 (最初のインデックス, 最後のインデックス) のリストを返す。

    音高の幅が width に収まる区間のうち、最も長いものから順に取り出す。
    区間の端は、音高が区間の中央値の近くにあるところまで縮める。
    必要な長さは、区間の前後の動きが小さいほど長くする。
    """
    step = max(1, int(round(STAY_MIN_MS / FRAME_PERIOD)))
    stays, ranges = [], [(0, len(pitch) - 1)]
    while ranges:
        first, last = ranges.pop()
        # first から last の範囲で最も長い区間を探す
        best, i = None, first
        for j in range(first, last + 1):
            while np.ptp(pitch[i:j + 1]) > width:
                i += 1
            if best is None or j - i > best[1] - best[0]:
                best = (i, j)
        if best is None or times[best[1]] - times[best[0]] < STAY_MIN_MS:
            continue
        i, j = best
        ranges += [(first, i - 1), (j + 1, last)]
        near = np.flatnonzero(
            np.abs(pitch[i:j + 1] - np.median(pitch[i:j + 1])) <= width / 2)
        i, j = int(i + near[0]), int(i + near[-1])
        # 前後の動き (行って戻る動きも数えるように、2点の差ではなく幅で測る)
        move = max(np.ptp(pitch[max(i - step, 0):i + 1]), np.ptp(pitch[j:j + step + 1]), 1e-9)
        if times[j] - times[i] >= np.clip(
                STAY_MIN_MS * STAY_FAST_MOVE / move, STAY_MIN_MS, STAY_MAX_MS):
            stays.append((i, j))
    return sorted(stays)


def place_points(grid, curve, borders, levels, first_anchor, joined, min_move, unit=None):
    """歌い回しを表すピッチ点を選ぶ。

    置くのは、音高がとどまる区間の両端と、その外にある山と谷(折り返し点)だけ。
    ノートごとの、点 (時刻, 音高) のリストと、点の間の曲線の形状のリストを返す。
    joined: 最初のノートが、その前のノートとつながっているか
    min_move: 残す動きの最小の大きさ[10cent]
    unit: 点の音高を丸める単位[cent]
    """
    # ノートの曲線どうしの継ぎ目。必ずノート本来の高さを通るようにする。
    anchors = first_anchor + [
        (find_seam_time(grid, curve, level, t0, t1), level)
        for level, t0, t1 in zip(levels[:-1], borders[:-2], borders[1:-1])]
    anchors.append((float(borders[-1]), levels[-1]))
    curve = fit_to_anchors(grid, curve, anchors)

    stays = find_stays(grid, curve, min_move)
    staying = np.zeros(len(grid), dtype=bool)
    for i, j in stays:
        staying[i:j + 1] = True
    turns = [(float(grid[i]), round_pitch(curve[i], unit))
             for i in significant_extrema(curve, min_move, with_ends=True) if not staying[i]]

    all_points, all_shapes = [], []
    for k, level in enumerate(levels):
        (t_first, y_first), (t_last, _) = anchors[k], anchors[k + 1]
        # 前のノートとつなぐ最初の区間は、短くしすぎない
        earliest = t_first + (MIN_TRANSITION_MS if joined or k > 0 else MIN_INTERVAL)
        # 山と谷を優先する。継ぎ目のすぐあとにあるものは、捨てずに後ろへずらす
        # (ずらす余地がない短いノートでは、そのままにする)
        candidates = [(max(t, earliest) if earliest <= t_last - MIN_INTERVAL else t, y)
                      for t, y in turns if t > t_first]
        for i, j in stays:
            # とどまる高さは、ノートの高さ(か前のノートの高さ)に近ければ、それに合わせる
            height = float(np.median(curve[i:j + 1]))
            height = min((level, y_first), key=lambda y: abs(y - height)) \
                if min(abs(level - height), abs(y_first - height)) <= min_move \
                else round_pitch(height, unit)
            t_start, t_end = max(float(grid[i]), earliest), min(float(grid[j]), t_last)
            if t_end - t_start >= MIN_INTERVAL:
                candidates += [(t_start, height), (t_end, height)]
        points = select_points(anchors[k], anchors[k + 1], candidates)
        all_points.append(points)
        all_shapes.append([rule_shape(curve, grid, p0, p1)
                           for p0, p1 in zip(points[:-1], points[1:])])
    return all_points, all_shapes


def read_settings(path_ust) -> tuple:
    """実行時に選ばれた (表現の細かさ, 丸める単位) を、一時フォルダの設定ファイルから読む。"""
    path = join(dirname(path_ust), SETTINGS_FILE) if path_ust else ''
    if not isfile(path):
        return DEFAULT_DETAIL, PBY_UNIT_CENT
    with open(path, encoding='utf-8') as f:
        detail, unit = f.read().split()
    return detail.lower(), int(unit)


def write_pitch(ust, pitch, times, detail=None, unit=None):
    """曲全体のピッチ点を登録する。

    detail: 表現の細かさ (DETAIL_LEVELS のキー)
    unit: ピッチ点の音高を丸める単位[cent] (PBY_UNITS のどれか)
    """
    detail, unit = detail or DEFAULT_DETAIL, unit or PBY_UNIT_CENT
    if detail not in DETAIL_LEVELS:
        raise ValueError(f'表現の細かさは {tuple(DETAIL_LEVELS)} のどれかで指定してください。({detail})')
    if unit not in PBY_UNITS:
        raise ValueError(f'丸める単位は {PBY_UNITS} のどれかで指定してください。({unit})')
    min_move = DETAIL_LEVELS[detail] / 10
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
        write_phrase(notes[i:end], borders[i], pitch, times, lead, previous_level, min_move, unit)
        i = end


def main(path_f0, path_plugin, detail=None, unit=None):
    """f0をUTAUのピッチに変換して、プラグイン用一時ファイルを上書きする。

    detail: 表現の細かさ。'simple', 'detailed' のどちらか
    unit: ピッチ点の音高を丸める単位[cent]
    """
    ust = utaupy.utauplugin.load(path_plugin)
    pitch, times = load_f0(path_f0)
    detail, unit = detail or DEFAULT_DETAIL, unit or PBY_UNIT_CENT
    print(f'各ノートにピッチ点を登録します。(detail: {detail}, round: {unit} cent)')
    write_pitch(ust, pitch, times, detail, unit)
    print('TMPファイルを上書きします。')
    ust.write(path_plugin)
    print('完了しました。')


if __name__ == '__main__':
    print('f0_feedbacker.py (2027-01-02) ---------------------------')
    parser = ArgumentParser()
    parser.add_argument('--f0', help='f0.csvのパス')
    parser.add_argument('--feedback', help='UTAUにフィードバックするために上書きするtmpファイル')
    parser.add_argument('--ust', help='一時フォルダにあるUSTファイルのパス')
    parser.add_argument('--detail', choices=tuple(DETAIL_LEVELS),
                        help='表現の細かさ (指定しなければ画面で選んだもの)')
    parser.add_argument('--round', type=int, choices=PBY_UNITS,
                        help='ピッチ点の音高を丸める単位[cent] (指定しなければ画面で選んだもの)')
    # 使わない引数は無視
    args, _ = parser.parse_known_args()
    # 実行引数を渡して処理
    selected = read_settings(args.ust)
    main(args.f0, args.feedback, args.detail or selected[0], args.round or selected[1])
