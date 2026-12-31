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


def pitch_curve(note, t):
    """UTAUと同じ方法でピッチ曲線を計算する[10cent]"""
    x = np.cumsum(note.pbw) + note.pbs[0]
    y = np.array(note.pby)
    k = np.clip(np.searchsorted(x, t, side='right'), 1, len(x) - 1)
    r = np.clip((t - x[k - 1]) / np.maximum(x[k] - x[k - 1], 1e-9), 0, 1)
    ratio = [fb.PITCH_SHAPES[note.pbm[i]](v) for i, v in zip(k, r)]
    return y[k - 1] + (y[k] - y[k - 1]) * np.array(ratio)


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
    assert np.allclose(fb.find_inflections(y, extrema), [50, 100, 150, 200, 250], atol=1)


@pytest.mark.parametrize('shape', ['', 'j', 'r', 's'])
def test_choose_shape(shape):
    times = np.arange(0, 205, 5.0)
    pitch = 30 * fb.PITCH_SHAPES[shape](times / 200)
    assert fb.choose_shape(pitch, times, 0, 200) == shape


def test_feedback_reproduces_f0(tmp_path):
    """テンポ変更や端数のあるノートでも、元のf0とずれないこと"""
    path = make_plugin(tmp_path / 'a.tmp', [('R', 480, 60)] + [
        ('あ', 233, 60 + i % 3) for i in range(60)] + [
        ('あ', 481, 62, 171.3), ('あ', 480, 60)])
    total = sum(n.length_ms for n in utaupy.utauplugin.load(path).notes)
    t = np.arange(0, total + 5, 5)
    f0 = 280 * 2 ** (0.05 * np.sin(2 * np.pi * t / 330) + 0.1 * np.sin(t / 2000))
    f0[200:210] = 0  # 無声
    np.savetxt(tmp_path / 'f0.csv', f0)
    fb.main(str(tmp_path / 'f0.csv'), path)
    pitchbend_cleaner.main(path)

    pitch, times = fb.load_f0(str(tmp_path / 'f0.csv'))
    start = 0
    for note in utaupy.utauplugin.load(path).notes:
        length = note.length_ms
        if note.lyric == 'あ':
            assert len(note.pbw) == len(note.pby) == len(note.pbm)
            assert abs(sum(note.pbw) - length) <= 0.5
            x = np.arange(0, length - 2, 5.0)
            expected = np.interp(start + x, times, pitch) - 10 * (note.notenum - 69)
            assert np.max(np.abs(pitch_curve(note, x) - expected)) < 1  # 10cent未満
        start += length


def test_extension_path_does_not_need_utau(monkeypatch):
    def fail():
        raise FileNotFoundError
    monkeypatch.setattr(utaupy.utau, 'utau_root', fail)
    assert enulib.extensions.parse_extension_path('%e/a.py').endswith('/a.py')
