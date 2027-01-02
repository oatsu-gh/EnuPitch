"""モデルがなくても実行できる部分のテスト。 python -m pytest tests"""
import sys
from os.path import abspath, dirname, join

import numpy as np
import pytest
import utaupy

ROOT = dirname(dirname(abspath(__file__)))
sys.path[:0] = [ROOT, join(ROOT, 'extensions')]

import enulib.extensions  # noqa: E402
import f0_feedbacker as fb  # noqa: E402
import pitchbend_cleaner  # noqa: E402
from enulib.f0_engine import repair_boundaries  # noqa: E402
from enulib.lyric import normalize_notes, split_lyric  # noqa: E402

TABLE = {'か': ['k', 'a'], 'た': ['t', 'a'], 'い': ['i'], 'あ': ['a'],
         'しょ': ['sh', 'o'], 'っ': ['cl'], 'R': ['pau']}


def make_plugin(path, notes, tempo=120):
    """(歌詞, 長さ, 音高[, テンポ]) のリストからプラグイン用一時ファイルを作る"""
    text = f'[#VERSION]\nUST Version1.2\n[#SETTING]\nTempo={tempo}\nTracks=1\nMode2=True\n'
    for i, (lyric, length, notenum, *rest) in enumerate(notes):
        text += f'[#{i:04}]\nLength={length}\nLyric={lyric}\nNoteNum={notenum}\n'
        text += ''.join(f'Tempo={x}\n' for x in rest)
    path.write_text(text, encoding='cp932')
    return str(path)


def note_curve(ust, i, t):
    """i番目のノートの曲線を計算する[10cent]。tはノート先頭基準[ms]"""
    note = ust.notes[i]
    x = np.cumsum([note.pbs[0]] + list(note.pbw))
    y = np.array([note.pbs[1]] + list(note.pby))
    if i > 0 and not fb.is_rest(ust.notes[i - 1]):
        y[0] = 10 * (ust.notes[i - 1].notenum - note.notenum)
    k = np.clip(np.searchsorted(x, t, side='right'), 1, len(x) - 1)
    r = np.clip((t - x[k - 1]) / np.maximum(x[k] - x[k - 1], 1e-9), 0, 1)
    shapes = note.pbm or [''] * len(note.pbw)
    ratio = [fb.PITCH_SHAPES[shapes[j - 1]](v) for j, v in zip(k, r)]
    return y[k - 1] + (y[k] - y[k - 1]) * np.array(ratio)


def utau_pitch(ust):
    """UTAU 0.4.19と同じ規則で、1msごとの音高[10cent]を計算する。休符はnan。

    前のノートの曲線に、次のノートの曲線が差分として足される。
    ビブラートは、そのノートの範囲にだけ足される。
    """
    result = []
    for i, note in enumerate(ust.notes):
        t = np.arange(round(note.length_ms), dtype=float)
        if fb.is_rest(note):
            result.append(np.full(len(t), np.nan))
            continue
        y = note_curve(ust, i, t) + fb.note_level(note)
        if i + 1 < len(ust.notes) and not fb.is_rest(ust.notes[i + 1]):
            y += (note_curve(ust, i + 1, t - note.length_ms)
                  + 10 * (ust.notes[i + 1].notenum - note.notenum))
        if note.vbr:
            y += fb.utau_vibrato(t, note.length_ms, note.vbr)
        result.append(y)
    return np.concatenate(result)


@pytest.mark.parametrize('lyric, expected', [
    ('か', ['か']), ('かっ', ['か', 'っ']), ('しょっ', ['しょ', 'っ']),
    ('', ['R']), ('-', ['R']), ('k a', ['k a']), ('+', ['い'])])
def test_split_lyric(lyric, expected):
    assert split_lyric(lyric, TABLE, previous_lyric='い') == expected


def test_normalize_notes_keeps_total_length(tmp_path):
    ust = utaupy.utauplugin.load(make_plugin(
        tmp_path / 'a.tmp', [('かっ', 241, 60), ('しょ', 1, 60), ('かたっ', 2, 60)]))
    normalize_notes(ust, TABLE)
    assert [n.lyric for n in ust.notes] == ['か', 'っ', 'しょ', 'か']
    assert sum(n.length for n in ust.notes) == 244


def test_repair_boundaries():
    result = np.array(repair_boundaries([0, 50, 40, 41, 200], [5, 5, 5, 5]))
    assert result[0] == 0 and result[-1] == 200
    assert np.all(np.diff(result) >= 5)


@pytest.fixture(name='feedback')
def fixture_feedback(tmp_path):
    """ノートの高さに沿ってなめらかに動く、ビブラート付きのf0を書き戻す"""
    path = make_plugin(tmp_path / 'a.tmp', [('R', 480, 60)] + [
        ('あ', 333 + i % 2, 60 + 3 * (i % 3)) for i in range(40)] + [
        ('あ', 481, 62, 171.3), ('あ', 480, 58), ('R', 480, 60),
        ('あ', 480, 64), ('あ', 1, 65), ('あ', 480, 60)])
    ust = utaupy.utauplugin.load(path)
    t = np.arange(0, sum(n.length_ms for n in ust.notes) + 5, 5)
    ends = np.cumsum([n.length_ms for n in ust.notes])
    index = np.minimum(np.searchsorted(ends, t, side='right'), len(ends) - 1)
    pitch = np.array([fb.note_level(n) for n in ust.notes])[index]
    pitch = np.convolve(np.pad(pitch, 10, mode='edge'), np.hanning(23)[1:-1] / 11, 'valid')
    pitch += 4 * np.sin(2 * np.pi * t / 180)
    np.savetxt(tmp_path / 'f0.csv', 440 * 2 ** (pitch / 120))
    fb.main(str(tmp_path / 'f0.csv'), path)
    pitchbend_cleaner.main(path)
    return utaupy.utauplugin.load(path), pitch, t


def test_feedback_reproduces_f0(feedback):
    ust, pitch, times = feedback
    result = utau_pitch(ust)
    error = result - np.interp(np.arange(len(result)), times, pitch)
    # 最後の極端に短いノートの前後は、元の音高を再現できないので除く
    border = round(sum(n.length_ms for n in ust.notes[:43]))
    assert np.sqrt(np.nanmean(error[:border] ** 2)) < 3  # 30cent未満


def test_feedback_format(feedback):
    ust, _, _ = feedback
    for previous, note in zip(ust.notes[:-1], ust.notes[1:]):
        if fb.is_rest(note):
            continue
        assert len(note.pbw) == len(note.pby) == len(note.pbm or note.pbw)
        assert min(note.pbw) >= 0
        assert all(y * 10 % fb.PBY_UNIT_CENT == 0 for y in note.pby + [note.pbs[1]])
        assert note.pby[-1] == 0
        # UTAUは時刻が負でないPBSの高さを無視する
        assert -previous.length_ms <= note.pbs[0] <= 0
        assert note.pbs[0] < 0 or previous.length < 5


def test_no_cliff_after_editing_notes(feedback):
    """ノートの高さや長さをあとから変えても、継ぎ目に段差ができないこと"""
    ust, _, _ = feedback
    for i, note in enumerate(ust.notes[:42]):
        if not fb.is_rest(note):
            note.notenum += (0, 4, -3)[i % 3]
            note.length = note.length + (0, 100)[i % 2]
    result = utau_pitch(ust)
    border = round(sum(n.length_ms for n in ust.notes[:42]))
    assert np.nanmax(np.abs(np.diff(result[:border]))) < 5  # 1msあたり50cent未満


def test_previous_note_outside_selection(tmp_path):
    path = make_plugin(tmp_path / 'a.tmp', [('あ', 480, 60)])
    text = (tmp_path / 'a.tmp').read_text(encoding='cp932')
    (tmp_path / 'a.tmp').write_text(text.replace(
        '[#0000]', '[#PREV]\nLength=480\nLyric=あ\nNoteNum=64\n[#0000]'), encoding='cp932')
    np.savetxt(tmp_path / 'f0.csv', np.full(110, 261.6256))
    fb.main(str(tmp_path / 'f0.csv'), path)
    note = utaupy.utauplugin.load(path).notes[0]
    assert note.pbs == [-fb.LEAD_MS, 0] and note.pby[-1] == 0


def test_extension_path_does_not_need_utau(monkeypatch):
    def fail():
        raise FileNotFoundError
    monkeypatch.setattr(utaupy.utau, 'utau_root', fail)
    assert enulib.extensions.parse_extension_path('%e/a.py').endswith('/a.py')


# UTAU 0.4.19 が resampler に渡した音高[cent]の実測値。
# 長さ1000msのノートの 500ms から 31.25ms ごと (テンポ120で6サンプルごと)
MEASURED_VIBRATO = {
    (50, 200, 100, 25, 25, 0, 50): [
        0, 34, 72, 51, -23, -47, 14, 108, 150, 103, 9, -49, -18, 54, 70, 31, 0],
    (50, 200, 100, 0, 0, -25, -50): [
        34, 4, -90, -149, -119, -28, 43, 31, -53, -135, -141, -66, 23, 47, -15, -109, 0],
    (33, 150, 40, 60, 60, 0, 0): [
        0, 0, 0, 0, 0, 0, 3, 9, -4, -23, -8, 31, 18, -9, -12, 0, 0],
}


@pytest.mark.parametrize('vbr', MEASURED_VIBRATO)
def test_utau_vibrato_matches_utau(vbr):
    t = 500 + 31.25 * np.arange(17)
    result = 10 * fb.utau_vibrato(t, 1000, vbr)
    # ビブラートの最初の1サンプルだけは、UTAUの値が式より小さくなる
    assert np.allclose(result[1:], MEASURED_VIBRATO[vbr][1:], atol=6)


def feedback_single_note(tmp_path, wave, length=1920, extra=''):
    """高さ60・長さlength[tick]のノートに、ノートの高さからのずれ wave(t)[10cent] を書き戻す。

    前後に休符を置く。書き戻したあとのノートと、元の音高、UTAUが出す音高を返す。
    """
    path = make_plugin(tmp_path / 'a.tmp', [('R', 480, 60), ('あ', length, 60), ('R', 480, 60)])
    text = (tmp_path / 'a.tmp').read_text(encoding='cp932')
    (tmp_path / 'a.tmp').write_text(
        text.replace('NoteNum=60\n', 'NoteNum=60\n' + extra), encoding='cp932')
    ust = utaupy.utauplugin.load(path)
    start, end = ust.notes[0].length_ms, ust.notes[0].length_ms + ust.notes[1].length_ms
    t = np.arange(0, end + 500, 5.0)
    inside = (t >= start) & (t < end)
    pitch = np.full(len(t), fb.note_level(ust.notes[1]))
    pitch[inside] += wave(t[inside] - start)
    np.savetxt(tmp_path / 'f0.csv', 440 * 2 ** (pitch / 120))
    fb.main(str(tmp_path / 'f0.csv'), path)
    pitchbend_cleaner.main(path)
    ust = utaupy.utauplugin.load(path)
    t = np.arange(round(start), round(end), dtype=float)
    return ust.notes[1], np.interp(t, np.arange(len(pitch)) * 5.0, pitch), utau_pitch(ust)[
        round(start):round(end)]


def has_vibrato(note) -> bool:
    return note.vbr is not None and note.vbr[0] > 0 and note.vbr[2] > 0


@pytest.mark.parametrize('vbr', [
    (60, 170, 40, 20, 10, 0, 0), (100, 140, 25, 10, 10, 30, 0), (35, 220, 70, 50, 30, -20, 0)])
def test_vibrato_is_reproduced(tmp_path, vbr):
    """UTAUのビブラートと同じ形の揺れから、元に近い値を決められること"""
    note, pitch, result = feedback_single_note(
        tmp_path, lambda t: fb.utau_vibrato(t, 2000, vbr))
    assert has_vibrato(note)
    ratio, period, depth, fade_in, fade_out = note.vbr[:5]
    assert abs(period - vbr[1]) <= 0.08 * vbr[1] and abs(depth - vbr[2]) <= 0.2 * vbr[2]
    assert abs(ratio - vbr[0]) <= 8
    assert abs(fade_in - vbr[3]) <= 15 and abs(fade_out - vbr[4]) <= 15
    # 「高さ」は使わない
    assert note.vbr[6] == 0
    # 位相は長さの誤差を打ち消すように決まるので、波形で比べる
    assert np.sqrt(np.mean((result - pitch) ** 2)) < 0.3 * vbr[2] / 10
    # ピッチ点は、揺れを除いた平らな曲線だけを表す
    assert len(note.pby) <= 2 and max(abs(y) for y in note.pby) == 0


def test_vibrato_is_removed_from_pitch_points(tmp_path):
    """ゆっくりした音高の動きはピッチ点で、速い揺れはビブラートで表すこと"""
    def wave(t):
        return 10 * np.sin(np.pi * t / 2000) + fb.utau_vibrato(
            t, 2000, (70, 175, 35, 20, 15, 0, 0))
    note, pitch, result = feedback_single_note(tmp_path, wave)
    assert has_vibrato(note) and abs(note.vbr[1] - 175) <= 6 and abs(note.vbr[2] - 35) <= 5
    assert len(note.pby) <= 6 and note.vbr[6] == 0 and max(note.pby) == 10
    assert np.sqrt(np.mean((result - pitch) ** 2)) < 2.5


@pytest.mark.parametrize('wave', [
    lambda t: np.zeros(len(t)),
    lambda t: 0.3 * np.sin(2 * np.pi * t / 170),                      # 浅すぎる
    lambda t: 4 * np.sin(2 * np.pi * t / 600),                        # 遅すぎる
    lambda t: 4 * np.sin(2 * np.pi * t / 35),                         # 速すぎる
    lambda t: 4 * np.sin(2 * np.pi * t / 170) * (t > 1700),           # 2周期に満たない
    lambda t: 4 * np.sin(2 * np.pi * t / 170) * (t < 700),            # ノートの途中で終わる
    lambda t: 8 * np.exp(-t / 80) * np.cos(2 * np.pi * t / 170),      # 出だしのしゃくり
], ids=['flat', 'shallow', 'slow', 'fast', 'short', 'ends_early', 'overshoot'])
def test_no_vibrato(tmp_path, wave):
    note, pitch, result = feedback_single_note(
        tmp_path, wave, extra='VBR=65,180,35,20,20,0,0,0\n')
    # もとのビブラートが残らないこと
    assert not has_vibrato(note) and note['VBR'] == fb.NO_VIBRATO
    assert np.sqrt(np.mean((result - pitch) ** 2)) < 3


def test_vibrato_entry_is_not_added_without_vibrato(tmp_path):
    note, _, _ = feedback_single_note(tmp_path, lambda t: np.zeros(len(t)))
    assert 'VBR' not in note


def test_vibrato_in_joined_notes(tmp_path):
    """休符を挟まずに続くノートのそれぞれに、ビブラートを付けること"""
    path = make_plugin(tmp_path / 'a.tmp', [('R', 480, 60)] + [
        ('あ', 1920, 60 + 2 * (i % 2)) for i in range(4)] + [('R', 480, 62)])
    ust = utaupy.utauplugin.load(path)
    t = np.arange(0, sum(n.length_ms for n in ust.notes) + 5, 5)
    # 休符は500ms、ノートは2000ms
    index = np.clip((t - 500) // 2000 + 1, 0, 5).astype(int)
    pitch = np.array([fb.note_level(n) for n in ust.notes])[index]
    pitch = np.convolve(np.pad(pitch, 10, mode='edge'), np.hanning(23)[1:-1] / 11, 'valid')
    for i in range(4):
        pitch += fb.utau_vibrato(t - 500 - 2000 * i, 2000, (60 + 10 * i, 180, 40, 20, 10, 0, 0))
    np.savetxt(tmp_path / 'f0.csv', 440 * 2 ** (pitch / 120))
    fb.main(str(tmp_path / 'f0.csv'), path)
    pitchbend_cleaner.main(path)
    ust = utaupy.utauplugin.load(path)
    for i, note in enumerate(ust.notes[1:5]):
        assert has_vibrato(note) and len(note.pby) <= 5
        assert abs(note.vbr[0] - 60 - 10 * i) <= 5 and abs(note.vbr[1] - 180) <= 8
    result = utau_pitch(ust)[500:8500]
    error = result - np.interp(np.arange(500, 8500), t, pitch)
    assert np.sqrt(np.mean(error ** 2)) < 2.5



def test_seam_is_where_f0_crosses_note_level():
    """継ぎ目は、f0がノートの高さを最後に横切る時刻になること"""
    t = np.arange(0, 1005, 5.0)
    # 0〜1000msのノート。高さ0を250, 500, 750msで横切り、そのあとは下がり続ける
    pitch = 3 * np.sin(2 * np.pi * t / 500)
    pitch[t > 750] = -(t[t > 750] - 750) * 0.02
    assert abs(fb.find_seam_time(t, pitch, 0, 0, 1000) - 750) <= 5


def test_seam_without_crossing_is_nearest_to_note_level():
    """f0がノートの高さに届かないときは、最も近づく時刻を継ぎ目にすること"""
    t = np.arange(0, 1005, 5.0)
    pitch = -2 - 30 * np.abs(t - 600) / 600
    assert abs(fb.find_seam_time(t, pitch, 0, 0, 1000) - 600) <= 10


def make_vibrato_curve(length=1500.0):
    """後半にビブラートのかかった、1ノートぶんの音高を返す。"""
    t = np.arange(0, length + 5, 5.0)
    vbr = [60, 180, 40, 20, 20, 30, 0]
    return t, fb.utau_vibrato(t, length, vbr), vbr


def test_rule_vibrato_reads_parameters_from_extrema():
    """ルールベースでも、揺れの山と谷からVBRの値が決まること"""
    t, pitch, truth = make_vibrato_curve()
    vbr = fb.rule_vibrato(t, pitch, 0, 1500)
    assert vbr is not None and vbr[6] == 0
    assert abs(vbr[1] - truth[1]) <= 10  # 周期
    assert abs(vbr[2] - truth[2]) <= 8  # 深さ
    assert abs(vbr[0] - truth[0]) <= 8  # 長さ
    error = fb.utau_vibrato(t, 1500, vbr) - pitch
    assert np.sqrt(np.mean(error ** 2)) < 1.5  # 15cent
    # 揺れのない音高には付けない
    assert fb.rule_vibrato(t, np.zeros(len(t)), 0, 1500) is None


def test_rule_shape_follows_curve():
    """形状は区間の中央の音高から決まること。直線は選ばないこと"""
    t = np.arange(0, 205, 5.0)
    for shape, func in fb.PITCH_SHAPES.items():
        expected = '' if shape == 's' else shape
        assert fb.rule_shape(10 * func(t / 200), t, (0.0, 0.0), (200.0, 10.0)) == expected
    assert fb.rule_shape(np.zeros(len(t)), t, (0.0, 0.0), (200.0, 0.0)) == ''


def test_vibrato_is_taken_from_regular_part():
    """周期のそろった揺れだけをビブラートにし、手前の不規則な揺れは含めないこと"""
    t = np.arange(0, 2005, 5.0)
    tail = fb.utau_vibrato(t, 2000, [40, 150, 30, 10, 10, 0, 0])
    # 前半に、周期のそろわない揺れを足す
    head = np.where(t < 900, 3 * np.sin(2 * np.pi * t / 400) * np.sin(2 * np.pi * t / 90), 0)
    vbr = fb.rule_vibrato(t, tail + head, 0, 2000)
    if True:
        assert vbr is not None and 30 <= vbr[0] <= 50 and abs(vbr[1] - 150) <= 10
    # 揺れが止まってからノートの終わりまでのほうが長いときは、ビブラートにしない
    early = np.where(t < 900, 3 * np.sin(2 * np.pi * t / 150), 0)
    assert fb.rule_vibrato(t, early, 0, 2000) is None


def test_vibrato_fading_from_note_start():
    """ノートの頭から始まって弱まっていく揺れも、出の長いビブラートにすること"""
    t = np.arange(0, 2005, 5.0)
    wave = 2 * np.clip(1 - (t - 300) / 1400, 0, 1) * np.sin(2 * np.pi * t / 170) * (t >= 85)
    vbr = fb.rule_vibrato(t, wave, 0, 2000)
    assert vbr is not None and vbr[0] >= 90 and abs(vbr[1] - 170) <= 3
    assert 10 <= vbr[2] <= 20 and vbr[3] <= 10 and vbr[4] >= 50
    assert np.sqrt(np.mean((fb.utau_vibrato(t, 2000, vbr) - wave) ** 2)) < 0.5


def test_move_to_next_note_is_not_vibrato():
    """次のノートへ移るときの大きな動きを、ビブラートの深さに取り込まないこと"""
    t = np.arange(0, 2005, 5.0)
    small = 0.6 * np.sin(2 * np.pi * t / 170) * (t > 300)
    move = np.where(t > 1700, 8 * np.sin(2 * np.pi * (t - 1700) / 180), 0)
    vbr = fb.rule_vibrato(t, small + move, 0, 2000)
    assert vbr is None or vbr[2] <= 10


def test_vibrato_period_and_phase():
    """周期と位相が、山と谷の時刻から決まること"""
    t = np.arange(0, 1505, 5.0)
    for period in (90, 133, 171, 240):
        truth = [70, period, 30, 20, 20, 37, 0]
        vbr = fb.rule_vibrato(t, fb.utau_vibrato(t, 1500, truth), 0, 1500)
        assert vbr is not None and abs(vbr[1] - period) <= 0.05 * period
        error = fb.utau_vibrato(t, 1500, vbr) - fb.utau_vibrato(t, 1500, truth)
        assert np.sqrt(np.mean(error ** 2)) < 1.0


def write_single_note(tmp_path, wave, unit=None, length=1920):
    """休符にはさまれた1ノート(2000ms)に wave(t)[10cent] の音高を書き戻して、ノートを返す。"""
    path = make_plugin(tmp_path / 'g.tmp', [('R', 480, 60), ('あ', length, 60), ('R', 480, 60)])
    t = np.arange(0, 3005, 5.0)
    pitch = fb.note_level(utaupy.utauplugin.load(path).notes[1]) + wave(t - 500)
    ust = utaupy.utauplugin.load(path)
    fb.write_pitch(ust, pitch, t, unit)
    return ust.notes[1]


def test_stable_note_has_no_points(tmp_path):
    """ノートの高さの近くで小さく揺れるだけなら、ピッチを動かさないこと"""
    note = write_single_note(tmp_path, lambda t: 1 + 0.8 * np.sin(2 * np.pi * t / 700))
    assert all(y == 0 for y in note.pby) and len(note.pby) <= 2


def test_scoop_is_one_low_point(tmp_path):
    """しゃくり: 下から入ってノートの高さに上がる"""
    note = write_single_note(tmp_path, lambda t: -15 * (1 - fb.s_curve(t / 150)))
    assert note.pbs[1] == -15 and len(note.pby) <= 3
    assert all(y in (-15, 0) for y in note.pby) and note.pby[-2:] == [0, 0]
    rise = np.cumsum([note.pbs[0]] + list(note.pbw))[list(note.pby).index(0) + 1]
    assert 100 <= rise <= 200  # 上がりきる時刻


def test_plateau_is_curve_line_curve(tmp_path):
    """途中でいったんとどまる動きは、曲線・水平・曲線で表すこと"""
    def wave(t):
        return -20 + 10 * fb.s_curve((t - 100) / 100) + 10 * fb.s_curve((t - 600) / 100)
    note = write_single_note(tmp_path, wave)
    heights = [note.pbs[1]] + list(note.pby)
    assert heights[:5] == [-20, -20, -10, -10, 0] and all(y == 0 for y in heights[5:])
    times = np.cumsum([note.pbs[0]] + list(note.pbw))
    assert 150 <= times[2] <= 250 and 550 <= times[3] <= 650


def test_overshoot_and_turn_are_single_points(tmp_path):
    """行き過ぎてから戻る動きや、こぶしのような短い山は、頂点の1点で表すこと"""
    def wave(t):
        return 12 * np.exp(-((t - 900) / 60) ** 2)
    note = write_single_note(tmp_path, wave)
    assert [y for y in note.pby if y != 0] == [10]


def test_threshold_follows_rounding_unit(tmp_path):
    """丸める単位を細かくするほど、小さな動きも残すこと"""
    def wave(t):
        return 3.5 * np.exp(-((t - 600) / 80) ** 2) + 0.8 * np.exp(-((t - 1300) / 60) ** 2)
    notes = {unit: write_single_note(tmp_path, wave, unit) for unit in fb.PBY_UNITS}
    counts = [len(notes[unit].pby) for unit in sorted(notes, reverse=True)]
    assert counts == sorted(counts) and counts[0] < counts[-1]
    assert all(y == 0 for y in notes[100].pby)        # 35centの山は、しきい値50centでは捨てる
    assert max(notes[50].pby) == 5                    # しきい値25centでは残す
    assert sorted(set(notes[10].pby)) == [0, 1, 4]    # しきい値5centなら、8centの山も残す


def test_unit_is_read_from_temp_dir(tmp_path):
    """画面で選んだ丸める単位を、一時フォルダのファイルから読むこと"""
    path_ust = str(tmp_path / 'temp.ust')
    assert fb.read_unit(path_ust) == fb.PBY_UNIT_CENT
    (tmp_path / fb.SETTINGS_FILE).write_text('10', encoding='utf-8')
    assert fb.read_unit(path_ust) == 10


@pytest.mark.parametrize('unit', fb.PBY_UNITS)
def test_heights_are_rounded_to_selected_unit(tmp_path, unit):
    """ピッチ点の高さが、選んだ単位の倍数になること"""
    note = write_single_note(tmp_path, lambda t: -13.7 * (1 - fb.s_curve(t / 150))
                             + 6.3 * np.exp(-((t - 900) / 60) ** 2), unit=unit)
    heights = [note.pbs[1]] + list(note.pby)
    assert all(abs(y * 10 / unit - round(y * 10 / unit)) < 1e-6 for y in heights)
    assert any(y != 0 for y in heights) or unit == 100
    with pytest.raises(ValueError):
        write_single_note(tmp_path, lambda t: 0 * t, unit=3)


def test_seam_stays_late_when_pitch_settles_near_note_level():
    """ノートの高さの近くで安定しているときは、継ぎ目をノートの終わり近くにすること"""
    t = np.arange(0, 1005, 5.0)
    pitch = np.where(t < 300, -3 + 0.02 * t, 0.5)   # 150msで横切り、その後 +5cent で安定
    assert fb.find_seam_time(t, pitch, 0.0, 0.0, 1000.0) >= 950


def test_pitch_fall_repair_is_limited():
    """休符の前の下がりを直すのは終わりの近くだけで、小さな下がりは直さないこと"""
    t = np.arange(0, 1005, 5.0)
    pitch = 20 - 20.5 * fb.s_curve(t / 800)            # ゆっくり下がって 5cent 低く終わる
    fixed = pitch.copy()
    fb.repair_pitch_fall(t, fixed, 1000.0, 0.0)
    assert np.array_equal(fixed, pitch)
    fall = -30 * fb.s_curve((t - 700) / 300)           # 終わりに向かって大きく下がる
    fixed = fall.copy()
    fb.repair_pitch_fall(t, fixed, 1000.0, 0.0)
    assert np.array_equal(fixed[t < 800], fall[t < 800]) and abs(fixed[-1]) < 1e-6



def test_stay_must_be_longer_when_pitch_moves_slowly():
    """速い動きの途中なら短くとどまるだけで区間にし、ゆるやかな動きの途中は区間にしないこと"""
    t = np.arange(0, 2005, 5.0)
    fast = 20 * fb.s_curve((t - 300) / 80) + 20 * fb.s_curve((t - 480) / 80)
    assert any(abs(fast[i] - 20) < 1 for i, _ in fb.find_stays(t, fast, 2.5))
    slow = 10 * np.sin(np.pi * t / 2000)
    assert fb.find_stays(t, slow, 2.5) == []


def test_turn_right_after_seam_is_kept(tmp_path):
    """ノートの継ぎ目のすぐあとにある谷を落とさないこと"""
    path = make_plugin(tmp_path / 'h.tmp', [('あ', 480, 60), ('あ', 480, 60), ('R', 480, 60)])
    t = np.arange(0, 1505, 5.0)
    ust = utaupy.utauplugin.load(path)
    pitch = fb.note_level(ust.notes[0]) - 10 * np.exp(-((t - 540) / 25) ** 2)
    fb.write_pitch(ust, pitch, t)
    assert min(ust.notes[1].pby) == -10


def test_short_dip_does_not_bend_whole_note(tmp_path):
    """短い谷の前後は、ノートの高さにとどまったままにすること"""
    note = write_single_note(tmp_path, lambda t: -10 * np.exp(-((t - 700) / 16) ** 2))
    times = np.cumsum([note.pbs[0]] + list(note.pbw))
    dip = list(note.pby).index(-10)
    assert note.pby[dip - 1] == 0 and note.pby[dip + 1] == 0
    assert times[dip + 2] - times[dip] <= 150


def test_stay_next_to_slow_drift_is_found():
    """とどまる区間の端がゆっくり動いていても、その先で大きく動いていれば区間にすること"""
    t = np.arange(0, 1005, 5.0)
    pitch = -10 * fb.s_curve(t / 80) - 0.3 * fb.s_curve((t - 100) / 200) \
        + 8 * fb.s_curve((t - 400) / 60)
    stays = [(t[i], t[j]) for i, j in fb.find_stays(t, pitch, 2.5)]
    assert any(start <= 150 and 300 <= end <= 420 for start, end in stays)
