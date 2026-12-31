#!/usr/bin/env python3
# Copyright (c) 2022-2026 oatsu
"""
TMPファイル(UTAUプラグインに渡されるUST似のファイル) を
フルラベル(full_score)に変換する。
"""
import utaupy

from .f0_engine import repair_boundaries


def reset_label_time(song, notes, frame_shift=50000):
    """USTのノート長からラベルの時刻[100ns]を計算しなおす。

    utaupyはノート長を20tick単位に丸めてから時刻を計算するので、
    20の倍数でないノートがあるたびに、以降のラベルの時刻がUSTからずれてしまう。
    """
    hts_notes = song.all_notes
    if len(hts_notes) != len(notes):
        raise ValueError(
            f'USTのノート数({len(notes)})とラベルのノート数({len(hts_notes)})が一致しません。')
    phonemes_2d = [[ph for syllable in note for ph in syllable]
                   for note in hts_notes]
    boundaries, time_ms = [0], 0
    for note in notes:
        time_ms += note.length_ms
        boundaries.append(round(time_ms * 10000 / frame_shift))
    # すべての音素に最低1フレームずつ割り当てられるようにする
    boundaries = repair_boundaries(boundaries, [len(v) for v in phonemes_2d])
    for phonemes, start, end in zip(phonemes_2d, boundaries[:-1], boundaries[1:]):
        for phoneme in phonemes:
            phoneme.start = int(start) * frame_shift
            phoneme.end = int(end) * frame_shift


def utauplugin2score(path_plugin_in, path_table, path_full_out, strict_sinsy_style=False):
    """
    UTAUプラグイン用のファイルをフルラベルファイルに変換する。
    """
    # プラグイン用一時ファイルを読み取る
    plugin = utaupy.utauplugin.load(path_plugin_in)
    # 変換テーブルを読み取る
    table = utaupy.table.load(path_table, encoding='utf-8')

    for note in plugin.notes:
        # 歌詞が無いか空白のノートを休符にする。
        if note.lyric.strip(' 　') == '':
            note.lyric = 'R'
        # フルラベルの区切り文字と干渉しないように符号を置換する
        if note.flags != '':
            note.flags = note.flags.replace('-', 'n')
            note.flags = note.flags.replace('+', 'p')
    # classを変更
    ust = plugin.as_ust()
    # フルラベル用のclassに変換
    song = utaupy.utils.ustobj2songobj(ust, table)
    # 時刻のずれを直す
    reset_label_time(song, ust.notes)
    # ファイル出力
    song.write(path_full_out, strict_sinsy_style)
