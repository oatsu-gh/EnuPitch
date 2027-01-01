#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
歌詞をモデルが扱える形に正規化する。

拡張機能とモデル付属のスクリプトは「1ノートに母音(または N, cl, pau)が1つだけ」
という前提で動いているので、それを満たさないノートがあると合成に失敗する。
"""
from copy import deepcopy

REST = 'R'
SOKUON = 'っ'
MAX_SOKUON_MS = 120
VOWEL_TO_KANA = {'a': 'あ', 'i': 'い', 'u': 'う', 'e': 'え', 'o': 'お',
                 'A': 'あ', 'I': 'い', 'U': 'う', 'E': 'え', 'O': 'お',
                 'N': 'ん', 'n': 'ん'}
NOT_CONSONANTS = set('aiueoAIUEON') | {'cl', 'pau', 'sil', 'br'}


def _count_nucleus(phonemes) -> int:
    return sum(ph in NOT_CONSONANTS for ph in phonemes)


def split_lyric(lyric: str, table: dict, previous_lyric: str = REST) -> list:
    """歌詞を、変換テーブルにある歌詞のリストに分割する。

    >>> table = {'か': ['k', 'a'], 'っ': ['cl'], 'あ': ['a'], 'R': ['pau']}
    >>> split_lyric('かっ', table)
    ['か', 'っ']
    >>> split_lyric('ー', table, previous_lyric='か')
    ['あ']
    """
    lyric = lyric.strip(' 　')
    if lyric in ('', '-', REST):
        return [REST]
    if lyric in table:
        return [lyric]
    # 「k a」のように音素を直接書いてある場合はそのまま使う
    phonemes = lyric.split()
    known_phonemes = {ph for phs in table.values() for ph in phs}
    if all(ph in known_phonemes for ph in phonemes) and _count_nucleus(phonemes) == 1:
        return [lyric]
    # 長い順に一致するものを探して分割する。テーブルにない文字は無視する。
    max_length = max(map(len, table))
    result, i = [], 0
    while i < len(lyric):
        for length in range(max_length, 0, -1):
            if lyric[i:i + length] in table and len(lyric[i:i + length]) == length:
                result.append(lyric[i:i + length])
                i += length
                break
        else:
            i += 1
    if len(result) > 0:
        return result
    # 長音や未知の歌詞は、歌詞の末尾か直前のノートの母音で代用する
    kana = VOWEL_TO_KANA.get(lyric[-1].lower()) or VOWEL_TO_KANA.get(
        table.get(previous_lyric, ['a'])[-1], 'あ')
    print(f'変換テーブルにない歌詞です。「{lyric}」を「{kana}」として扱います。')
    return [kana]


def _split_length(lyrics: list, length: int, tempo: float) -> list:
    """ノート長[tick]を歌詞ごとに分配する。促音は短めにする。"""
    n_sokuon = lyrics.count(SOKUON)
    n_others = len(lyrics) - n_sokuon
    sokuon = length // len(lyrics)
    if n_others > 0:
        sokuon = max(min(sokuon, round(MAX_SOKUON_MS * tempo / 125)), 1)
    lengths = []
    rest_length, rest_count = length - sokuon * n_sokuon, n_others
    for lyric in lyrics:
        if lyric == SOKUON:
            lengths.append(sokuon)
        else:
            lengths.append(rest_length // rest_count)
            rest_length -= lengths[-1]
            rest_count -= 1
    # 端数は最後のノートに含める
    lengths[-1] += length - sum(lengths)
    return lengths


def normalize_notes(ust, table: dict):
    """1ノートに母音が1つだけ含まれるように、歌詞を直してノートを分割する。

    曲全体の長さと各ノートの位置は変わらない。
    """
    new_notes = []
    previous_lyric = REST
    for note in ust.notes:
        lyrics = split_lyric(note.lyric, table, previous_lyric)
        # 分割できないほど短いとき
        if note.length < len(lyrics):
            lyrics = lyrics[:1]
        lengths = _split_length(lyrics, note.length, note.tempo)
        for lyric, length in zip(lyrics, lengths):
            new_note = deepcopy(note)
            new_note.lyric = lyric
            new_note.length = length
            new_notes.append(new_note)
        previous_lyric = lyrics[-1]
    ust.notes = new_notes
