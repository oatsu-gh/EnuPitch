#!/usr/bin/env python3
# Copyright (c) 2021-2026 oatsu
"""
EnuPitchの配布用zipを作る。(開発者用)

必要なもの:
- uv (https://docs.astral.sh/uv/)
- ONNXに変換済みのモデル (model フォルダ。convert_model_to_onnx.py を参照)

使い方:
    uv run --no-project prepare_enupitch_release.py

やること:
1. python.org から Windows 用の embeddable Python を取得する (SHA256 を照合)
2. uv.lock に書いてあるとおりのパッケージを、ハッシュを照合しながら入れる
3. スクリプトとモデルをコピーして zip にまとめる

Windows 以外のOSでも実行できる。ビルドに使うPythonには何もインストールしない。
"""
import hashlib
import shutil
import subprocess
import tomllib
import urllib.request
import zipfile
from argparse import ArgumentParser
from glob import glob
from os import makedirs, walk
from os.path import basename, dirname, exists, isdir, join, relpath, splitext
from tempfile import TemporaryDirectory

# 同梱するPython。更新するときは SHA256 も書き換える。
PYTHON_VERSION = '3.14.11'
PYTHON_EMBED_SHA256 = '52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964'
PYTHON_EMBED_URL = 'https://www.python.org/ftp/python/{0}/python-{0}-embed-amd64.zip'

ONNX_FILES = ['timelag_model.onnx', 'duration_model.onnx', 'lf0_model.onnx']
# 配布物に含めないもの
IGNORE_PATTERNS = ['__pycache__', '.mypy_cache', '.gitignore',
                   # ONNXに変換済みなので不要。pickle形式なので配らないほうが安全でもある。
                   '*.pth']
# onnxruntime が必要とする Visual C++ ランタイム
MSVC_DLL_PATTERN = 'msvcp140*.dll'
SITECUSTOMIZE = '''\
"""EnuPitch: 表示できない文字があってもエラーにしない"""
import sys

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(errors='backslashreplace')
'''


def sha256(path: str) -> str:
    """ファイルのSHA256を返す"""
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_onnx_models(model_root: str):
    """モデルがONNXに変換済みであることを確認する"""
    configs = glob(join(model_root, '*', 'acoustic_model.yaml'))
    if len(configs) == 0:
        raise FileNotFoundError(f'{model_root} フォルダにモデルがありません。')
    for config in configs:
        for name in ONNX_FILES:
            path = join(dirname(config), name)
            if not exists(path):
                raise FileNotFoundError(
                    f'{path} がありません。convert_model_to_onnx.py を実行してください。')


def download_python(path_zip: str, version: str, expected_sha256: str):
    """embeddable Python をダウンロードして、改変されていないことを確認する"""
    url = PYTHON_EMBED_URL.format(version)
    print(f'Downloading {url}')
    with urllib.request.urlopen(url, timeout=120) as response, open(path_zip, 'wb') as f:
        shutil.copyfileobj(response, f)
    actual = sha256(path_zip)
    print(f'SHA256: {actual}')
    if actual != expected_sha256:
        raise ValueError(
            f'{basename(path_zip)} のSHA256が想定と違います。\n'
            f'  想定: {expected_sha256 or "(未設定)"}\n  実際: {actual}\n'
            'Pythonのバージョンを変えたときは、python.org で配布されているものと'
            '一致することを確かめてから PYTHON_EMBED_SHA256 を書き換えてください。')


def setup_python(python_dir: str, path_zip: str):
    """embeddable Python を展開して、site-packages を読み込むようにする"""
    with zipfile.ZipFile(path_zip) as z:
        z.extractall(python_dir)
    # python3XX._pth があると、環境変数やレジストリ、ユーザーのsite-packagesを無視して
    # このフォルダの中だけを見るようになる。
    path_pth = glob(join(python_dir, 'python*._pth'))[0]
    with open(path_pth, encoding='utf-8') as f:
        s = f.read()
    assert '#import site' in s
    with open(path_pth, 'w', encoding='utf-8', newline='\r\n') as f:
        f.write(s.replace('#import site', 'import site'))


def install_packages(python_dir: str, python_version: str):
    """uv.lock のとおりにパッケージを入れる。

    ビルド済みのパッケージ(wheel)だけを使い、ハッシュが uv.lock と違えば失敗する。
    """
    site_packages = join(python_dir, 'Lib', 'site-packages')
    with TemporaryDirectory() as temp_dir:
        path_requirements = join(temp_dir, 'requirements.txt')
        subprocess.run(
            ['uv', 'export', '--frozen', '--no-dev', '--no-emit-project',
             '--format', 'requirements.txt', '--output-file', path_requirements],
            check=True, stdout=subprocess.DEVNULL)
        subprocess.run(
            ['uv', 'pip', 'install', '--require-hashes', '--no-deps',
             '--requirement', path_requirements, '--target', site_packages,
             '--python-platform', 'x86_64-pc-windows-msvc',
             '--python-version', '.'.join(python_version.split('.')[:2]),
             '--only-binary', ':all:', '--no-compile'],
            check=True)
    # python.exe と同じフォルダにないと読み込まれない
    for path in glob(join(site_packages, MSVC_DLL_PATTERN)):
        shutil.copy2(path, python_dir)
    # 日本語以外のWindowsで出力をファイルなどに書き出すとき、表示できない文字で止まらないようにする
    with open(join(site_packages, 'sitecustomize.py'), 'w', encoding='utf-8') as f:
        f.write(SITECUSTOMIZE)
    # コマンド類は使わない
    for name in ('Scripts', 'bin'):
        shutil.rmtree(join(site_packages, name), ignore_errors=True)


def write_text(path: str, text: str):
    """UTAUとコマンドプロンプトが読める形式でファイルに書く"""
    with open(path, 'w', encoding='cp932', newline='\r\n') as f:
        f.write(text)


def copy_documents(path_out: str):
    """markdownドキュメントをtxtファイルにしてコピーする"""
    for old_path in ('LICENSE.md', 'README.md'):
        new_path = join(path_out, f'{splitext(old_path)[0]}.txt')
        with open(old_path, encoding='utf-8') as f:
            s = f.read()
        # markdownからバックスラッシュを除く
        with open(new_path, 'w', encoding='utf-8') as f:
            f.write(s.replace('\\', ''))


def make_zip(path_zip: str, root_dir: str):
    """フォルダの中身をzipにまとめる"""
    with zipfile.ZipFile(path_zip, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for current_dir, dirs, files in walk(root_dir):
            dirs.sort()
            for name in sorted(files):
                path = join(current_dir, name)
                z.write(path, relpath(path, root_dir))


def main():
    """配布用のフォルダとzipを作る"""
    with open('pyproject.toml', 'rb') as f:
        default_version = tomllib.load(f)['project']['version']
    parser = ArgumentParser(description='EnuPitchの配布用zipを作る')
    parser.add_argument('--version', default=default_version,
                        help=f'EnuPitchのバージョン (既定値: {default_version})')
    parser.add_argument('--model', default='model', help='モデルを入れたフォルダ')
    parser.add_argument('--python-embed-zip',
                        help='ダウンロード済みの embeddable Python を使う (SHA256は照合する)')
    args = parser.parse_args()
    version = args.version.lstrip('v')
    check_onnx_models(args.model)

    # 配布物を入れるフォルダを作り直す
    name = f'EnuPitch-{version}'
    release_dir = join('_release', name)
    plugin_dir = join(release_dir, name)
    path_zip = join('_release', f'{name}.zip')
    if exists(release_dir):
        shutil.rmtree(release_dir)
    makedirs(plugin_dir)

    python_name = f'python-{PYTHON_VERSION}-embed-amd64'
    python_dir = join(plugin_dir, python_name)
    with TemporaryDirectory() as temp_dir:
        path_python_zip = args.python_embed_zip
        if path_python_zip is None:
            path_python_zip = join(temp_dir, f'{python_name}.zip')
            download_python(path_python_zip, PYTHON_VERSION, PYTHON_EMBED_SHA256)
        elif sha256(path_python_zip) != PYTHON_EMBED_SHA256:
            raise ValueError(f'{path_python_zip} のSHA256が PYTHON_EMBED_SHA256 と違います。')
        print(f'Extracting {python_name}')
        setup_python(python_dir, path_python_zip)
    print('Installing packages')
    install_packages(python_dir, PYTHON_VERSION)

    print('Copying scripts and models')
    ignore = shutil.ignore_patterns(*IGNORE_PATTERNS)
    shutil.copy2('enupitch.py', plugin_dir)
    for source, target in (('enulib', 'enulib'), ('extensions', 'extensions'),
                           (args.model, 'model')):
        assert isdir(source)
        shutil.copytree(source, join(plugin_dir, target), ignore=ignore)
    # モデルのフォルダに置いてある拡張機能を、このリポジトリの最新のものに更新する
    name = 'flag_separator_for_enupitch.py'
    for path in glob(join(plugin_dir, 'model', '*', '*', name)):
        print('Updating', path)
        shutil.copy2(join('extensions', name), path)
    copy_documents(plugin_dir)

    print('Creating enupitch.bat, plugin.txt and install.txt')
    write_text(join(plugin_dir, 'enupitch.bat'),
               f'@echo off\n\n{python_name}\\python.exe enupitch.py %*\n\nPAUSE\n')
    write_text(join(plugin_dir, 'plugin.txt'),
               f'name=EnuPitch v{version}\nexecute=.\\enupitch.bat\n')
    write_text(join(release_dir, 'install.txt'),
               '\n'.join(['type=editplugin',
                          f'folder={name}',
                          f'contentsdir={name}',
                          'description=ピッチを自動生成するUTAUプラグイン']))

    print(f'Creating {path_zip}')
    make_zip(path_zip, release_dir)
    print(f'SHA256: {sha256(path_zip)}')


if __name__ == '__main__':
    main()
