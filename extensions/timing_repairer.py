#!/usr/bin/env python3
# Copyright (c) 2022 oatsu
"""
発声開始時刻が逆転してエラーになるのを修復する。
"""
from argparse import ArgumentParser

import utaupy


def repair_label(path_label, time_unit=50000):
    """発声開始時刻が直前の音素の発声開始時刻より早くなっている音素を直す。
    """
    label = utaupy.label.load(path_label)
    for previous_phoneme, phoneme in zip(label[:-1], label[1:]):
        phoneme.start = max(previous_phoneme.start + time_unit, phoneme.start)
        previous_phoneme.end = phoneme.start
    label.write(path_label)


if __name__ == "__main__":
    print('timing_repairer.py------------------------------------')
    parser = ArgumentParser()
    parser.add_argument('--mono_timing', help='発声タイミングの情報を持ったモノラベルファイルのパス')
    # 使わない引数は無視
    args, _ = parser.parse_known_args()
    # 実行引数を渡して処理
    repair_label(path_label=args.mono_timing)
    print('-------------------------------------------------------')
