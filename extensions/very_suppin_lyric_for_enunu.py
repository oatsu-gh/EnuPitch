#!/usr/bin/env python3
# Copyright (c) 2020-2024 oatsu
"""
超歌詞すっぴんプラグイン
"""
import sys
from argparse import ArgumentParser
from os.path import abspath, dirname

import jaconv
import utaupy

sys.path.append(dirname(dirname(abspath(__file__))))
from enulib.lyric import normalize_notes  # pylint: disable=C0413


def force_lyric_zenkaku_hiragana(plugin):
    """
    歌詞に含まれるカタカナとひらがなを、全角ひらがなにする。
    破壊的処理
    """
    for note in plugin.notes:
        lyric = note.lyric
        # 半角カタカナを全角カタカナにする
        lyric = jaconv.h2z(lyric, kana=True, ascii=False, digit=False)
        # カタカナをひらがなにする
        lyric = jaconv.kata2hira(lyric).replace('ゔ', 'ヴ')
        # 無声化とかにつかう歌詞を適当に変更
        # 歌詞を上書きする
        note.lyric = lyric


def replace_special_lyric(plugin):
    """
    ブレスや語尾音素などの特殊歌詞を置換する
    """
    d_replace = {
        ' n': 'ん', ' s': ' す', ' t': ' っ', ' k': ' っ',
        ' h': ' R', ' -': ' R',
        '息': 'R', 'ぶれす': 'R', 'br': 'R',
        'づ': 'ず', 'を': 'お'
    }
    for note in plugin.notes:
        lyric = note.lyric
        for k, v in d_replace.items():
            lyric = lyric.replace(k, v)
        note.lyric = lyric


def suppin_lyric(plugin):
    """
    平仮名以外の文字を歌詞から削除する。
    """
    hiragana_list = [chr(i) for i in range(12353, 12436)]
    for note in plugin.notes:
        original_lyric = note.lyric
        # 休符のとき
        if original_lyric == 'R' or ' R' in original_lyric:
            new_lyric = 'R'
        # 休符でないときは平仮名以外の文字をすべて削除
        else:
            new_lyric = ''.join(
                [character for character in original_lyric if character in hiragana_list])
        # すっぴん化で歌詞が消滅した場合は元の歌詞を使う
        if len(new_lyric) == 0:
            note.lyric = original_lyric
        else:
            note.lyric = new_lyric


def join_R(plugin):
    """
    休符が連続しているときに結合する。
    """
    new_notes = []
    for note in plugin.notes:
        previous_note = new_notes[-1] if len(new_notes) > 0 else None
        # テンポが違う休符を結合すると、以降のノートの時刻やテンポがずれるので結合しない。
        if previous_note is not None \
                and note.lyric == 'R' and previous_note.lyric == 'R' \
                and note.tempo == previous_note.tempo:
            previous_note.length += note.length
        else:
            new_notes.append(note)
    plugin.notes = new_notes


def main():
    """
    平仮名にしてからすっぴん化する。
    """
    parser = ArgumentParser()
    parser.add_argument('--ust', help='USTファイルのパス')
    parser.add_argument('--table', help='歌詞→音素の変換テーブルのパス')
    # 使わない引数は無視
    args, _ = parser.parse_known_args()
    path_plugin = args.ust
    # 実行引数を渡して処理
    plugin = utaupy.utauplugin.load(path_plugin)
    force_lyric_zenkaku_hiragana(plugin)
    replace_special_lyric(plugin)
    suppin_lyric(plugin)
    if args.table is not None:
        normalize_notes(plugin, utaupy.table.load(args.table))
    join_R(plugin)
    plugin.write(path_plugin)


if __name__ == '__main__':
    print('very_suppin_lyric_for_enunu.py (2026-12-31) -----------')
    main()
    print('かしを ぜんぶ ひらがなの たんどくおんに したよ')
    print('-------------------------------------------------------')
