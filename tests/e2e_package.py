#!/usr/bin/env python3
"""
配布用zipを展開し、同梱のPythonでプラグインを実行して結果を確かめる。(Windows用)

    python tests/e2e_package.py _release/EnuPitch-0.3.0.zip

標準ライブラリだけで動く。スタイル選択画面は操作できないので、設定から外して実行する。
"""
import re
import subprocess
import sys
import zipfile
from glob import glob
from os import makedirs
from os.path import dirname, join
from tempfile import TemporaryDirectory

MELODY = [('さ', 240, 60), ('い', 240, 62), ('た', 480, 64), ('ら', 240, 67), ('ん', 240, 64)]
REST = ('R', 480, 60)
# 名前: (ノートのリスト, 追加の項目)。ノートは (歌詞, 長さ, 音高[, 追加の行])
CASES = {
    'basic': [REST] + MELODY * 2 + [REST],
    'no_rest': MELODY,
    'tempo': [('R', 480, 60, 'Tempo=150'), REST] + MELODY + [('R', 480, 60, 'Tempo=80')] + MELODY,
    'lyrics': [REST, ('かっ', 240, 60), ('た', 240, 62), ('- あ', 240, 60), ('a い', 240, 62),
               ('ー', 240, 60), ('+', 240, 60), ('あ強', 240, 67), ('la', 240, 64), ('', 480, 60),
               ('か', 240, 60, 'Flags=g-5B0'), ('息', 120, 60), REST],
    'short': [REST] + [('か', 30, 60), ('な', 15, 62), ('ま', 5, 64), ('さ', 70, 60)] * 6 + [REST],
    'one_note': [('あ', 480, 60)],
    'rest_only': [REST, REST],
}
PBY_UNIT = 5  # 50cent
# 同梱のPythonで実行する。ユーザーのsite-packagesを見に行かないことも確かめる。
IMPORT_CHECK = '''
import sys, numpy, scipy, onnxruntime, utaupy, yaml, jaconv, flet, colored_traceback
sys.path.insert(0, "extensions")
import enupitch_launcher_with_flet
print(sys.version)
print("numpy", numpy.__version__, "scipy", scipy.__version__,
      "onnxruntime", onnxruntime.__version__, "flet", flet.version.version)
assert not any("Users" in p and "site-packages" in p for p in sys.path), sys.path
'''


def make_plugin_text(notes) -> str:
    """UTAUがプラグインに渡す一時ファイルの内容を作る"""
    lines = ['[#VERSION]', 'UST Version 1.20', '[#SETTING]', 'Tempo=120.00',
             'VoiceDir=C:\\UTAU\\voice\\uta', 'CacheDir=C:\\x.cache', 'Mode2=True']
    for i, (lyric, length, notenum, *extra) in enumerate(notes):
        lines += [f'[#{i:04}]', f'Length={length}', f'Lyric={lyric}',
                  f'NoteNum={notenum}', 'PreUtterance='] + extra
    return '\n'.join(lines) + '\n'


def parse_notes(text: str) -> list:
    """一時ファイルからノートごとの項目を取り出す"""
    notes = []
    for section in re.split(r'^\[#', text, flags=re.M)[1:]:
        tag, *lines = section.splitlines()
        if tag[:4].isdigit():
            notes.append(dict(line.split('=', 1) for line in lines if '=' in line))
    return notes


def check_result(name: str, notes: list, before: str, after: str):
    """書き戻された一時ファイルを確かめる"""
    if name == 'rest_only':
        assert before == after, '休符だけなのに書き換えられた'
        return
    result = parse_notes(after)
    assert len(result) == len(notes), 'ノート数が変わった'
    for (lyric, length, notenum, *_), note in zip(notes, result):
        assert note['Lyric'] == lyric and int(note['Length']) == length
        assert int(note['NoteNum']) == notenum
        pbs = [float(x) for x in note['PBS'].split(';')]
        pbw = [float(x) for x in note['PBW'].split(',')]
        pby = [float(x) for x in note['PBY'].split(',')]
        if 'R' in lyric or lyric.strip() in ('', '-'):
            assert pby == [0], '休符にピッチがある'
            continue
        assert len(pbw) == len(pby) == len(note['PBM'].split(',')), '点の数が合わない'
        assert min(pbw) >= 0 and pbs[0] <= 0
        assert all(y % PBY_UNIT == 0 for y in pby + pbs[1:]), '音高が丸められていない'
        assert pby[-1] == 0
        # ノートの終わりより後ろまでピッチ点が続いていない (1msの丸めは許す)
        assert pbs[0] + sum(pbw) <= length * 2.5 + 1, 'ピッチ点がノートからはみ出している'


def disable_style_selector(plugin_dir: str):
    """スタイル選択画面(GUI)を拡張機能の一覧から外す"""
    for path in glob(join(plugin_dir, 'model', '*', 'config.yaml')):
        with open(path, encoding='utf-8') as f:
            lines = f.readlines()
        with open(path, 'w', encoding='utf-8') as f:
            f.writelines(x for x in lines if 'enupitch_launcher_with_flet' not in x)


def run_cases(plugin_dir: str, python_exe: str, work_dir: str):
    """テスト用の一時ファイルを作ってプラグインを実行し、失敗したものの名前を返す"""
    failed = []
    for name, notes in CASES.items():
        print(f'--- {name}', flush=True)
        path_plugin = join(work_dir, f'{name}.tmp')
        with open(path_plugin, 'w', encoding='cp932', newline='\r\n') as f:
            f.write(make_plugin_text(notes))
        with open(path_plugin, encoding='cp932') as f:
            before = f.read()
        # UTAUと同じく、プラグインのフォルダをカレントディレクトリにして実行する
        process = subprocess.run(
            [python_exe, 'enupitch.py', path_plugin],
            cwd=plugin_dir, stdin=subprocess.DEVNULL, check=False)
        try:
            assert process.returncode == 0, f'終了コード {process.returncode}'
            with open(path_plugin, encoding='cp932') as f:
                check_result(name, notes, before, f.read())
        except (AssertionError, KeyError) as error:
            print(f'NG: {name}: {error!r}', flush=True)
            failed.append(name)
    return failed


def main(path_zip: str):
    """全体の処理"""
    with TemporaryDirectory() as temp_dir:
        # 空白と日本語を含むフォルダに置いても動くこと
        root = join(temp_dir, 'UTAU プラグイン')
        with zipfile.ZipFile(path_zip) as z:
            z.extractall(root)
        plugin_dir = dirname(glob(join(root, '*', 'enupitch.bat'))[0])
        with open(join(plugin_dir, 'enupitch.bat'), encoding='cp932') as f:
            python_exe = join(plugin_dir, re.search(r'^(\S+python\.exe) ', f.read(), re.M)[1])

        print('--- 同梱パッケージの読み込み', flush=True)
        subprocess.run([python_exe, '-c', IMPORT_CHECK], cwd=plugin_dir, check=True)

        disable_style_selector(plugin_dir)
        work_dir = join(temp_dir, 'cache フォルダ')
        makedirs(work_dir)
        failed = run_cases(plugin_dir, python_exe, work_dir)
        if failed:
            sys.exit(f'失敗: {", ".join(failed)}')
        print(f'{len(CASES)}件すべて成功')


if __name__ == '__main__':
    main(sys.argv[1])
