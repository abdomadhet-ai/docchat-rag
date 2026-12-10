#!/bin/bash
# DocChat: double-click in Finder to stop the app if it is running.
PIDS=$(lsof -ti tcp:8501 2>/dev/null)
if [ -z "$PIDS" ]; then
  echo "DocChat is not running."
else
  kill $PIDS && echo "DocChat stopped."
fi
sleep 2
