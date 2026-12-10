#!/bin/bash
# DocChat launcher (macOS): double-click in Finder to start.
# The app opens in your browser. To stop it, close this Terminal window or double-click stop.command.
cd "$(dirname "$0")" || exit 1
PORT=8501
URL="http://localhost:$PORT"

if [ ! -x .venv/bin/python ]; then
  echo "Python environment (.venv) not found. See README -> Getting started."
  read -r -n1 -p "Press any key to close..."; exit 1
fi

if lsof -ti tcp:$PORT >/dev/null 2>&1; then
  echo "DocChat is already running -> $URL"
  open "$URL"; exit 0
fi

echo "Starting DocChat... (first start loads the AI models, ~30s)"
# Open the browser as soon as the server answers its health check.
( for _ in $(seq 1 180); do
    curl -fs "$URL/_stcore/health" >/dev/null 2>&1 && { open "$URL"; break; }
    sleep 1
  done ) &

exec .venv/bin/python -m streamlit run app.py --server.port=$PORT
