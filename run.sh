#!/usr/bin/env bash
set -e

echo "==================================================="
echo "  Starting ScriptMorph AI Handwriting Font Studio  "
echo "==================================================="

python3 -m pip install -r requirements.txt
python3 app.py
