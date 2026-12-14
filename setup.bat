@echo off
rem 作業フォルダ内に仮想環境(.venv)を作り、必要なライブラリを入れる
cd /d %~dp0
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
