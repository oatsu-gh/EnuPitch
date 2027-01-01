@echo off

rem For development. prepare_enupitch_release.py creates another enupitch.bat for distribution.
uv run --frozen enupitch.py %*

PAUSE
