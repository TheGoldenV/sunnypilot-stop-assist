#!/bin/bash
# Keeps the longtune settings page running on the comma. Started at boot from /data/continue.sh
# (see install.sh). Restarts the server if it exits. Only one copy runs at a time.
#   boot.sh boot   -> wait a little first so openpilot's own processes come up before us
PIDF=/tmp/longtune_boot.pid
OLD=$(cat "$PIDF" 2>/dev/null)
if [ -n "$OLD" ] && grep -q 'longtune/boot.sh' "/proc/$OLD/cmdline" 2>/dev/null; then exit 0; fi
echo $$ > "$PIDF"
[ "$1" = "boot" ] && sleep 25
cd /data/openpilot || exit 1
export PYTHONPATH=/data/openpilot
LOG=/data/longtune/server.log
while true; do
  [ "$(stat -c %s "$LOG" 2>/dev/null || echo 0)" -gt 500000 ] && : > "$LOG"
  echo "$(date '+%F %T') starting longtune server" >> "$LOG"
  nice -n 10 /usr/local/venv/bin/python3 /data/longtune/server.py >> "$LOG" 2>&1
  sleep 5
done
