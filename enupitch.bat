@echo off

rem 開発用。配布物の enupitch.bat は prepare_enupitch_release.py が作る。
uv run --frozen enupitch.py %*

PAUSE
