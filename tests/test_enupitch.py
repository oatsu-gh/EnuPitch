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
    ratio = [fb.PITCH_SHAPES[note.pbm[j - 1]](v) for j, v in zip(k, r)]
    return y[k - 1] + (y[k] - y[k - 1]) * np.array(ratio)


def utau_pitch(ust):
    """UTAU 0.4.19と同じ規則で、1msごとの音高[10cent]を計算する。休符はnan。

    前のノートの曲線に、次のノートの曲線が差分として足される。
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


def test_find_inflections_on_sine():
    # 周期100フレームの正弦波。極値は25, 75, ... 変曲点は50, 100, ...
    y = 20 * np.sin(2 * np.pi * np.arange(301) / 100)
    extrema = fb.find_extrema(y)
    assert extrema == [25, 75, 125, 175, 225, 275]
    inflections = fb.find_inflections(y, extrema)
    assert np.allclose(inflections, [50, 100, 150, 200, 250], atol=1)
    snapped = fb.snap_inflections(y, extrema, inflections)
    assert np.allclose([i for i, _ in snapped], [50, 100, 150, 200, 250], atol=1)
    assert all(level == 0 for _, level in snapped)


@pytest.mark.parametrize('shape', ['', 'j', 'r', 's'])
def test_choose_shape(shape):
    times = np.arange(0, 205, 5.0)
    pitch = 30 * fb.PITCH_SHAPES[shape](times / 200)
    assert fb.choose_shape(pitch, times, (0, 0), (200, 30)) == shape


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
        assert len(note.pbw) == len(note.pby) == len(note.pbm)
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
    assert np.nanmax(np.abs(np.diff(result[:border]))) < 3  # 1msあたり30cent未満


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
