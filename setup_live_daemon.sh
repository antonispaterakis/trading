#!/bin/zsh
# One-time setup: schedule live_daemon.py (alt-data collector + paper trader)
# to run hourly via cron. Idempotent — safe to run again.
#
# Remove later with:  crontab -l | grep -v live_daemon.py | crontab -
#
# macOS note: ~/Desktop is TCC-protected. If data_store/cron.log shows
# "Operation not permitted" after the first hour, grant cron Full Disk Access:
# System Settings -> Privacy & Security -> Full Disk Access -> add /usr/sbin/cron

set -e
REPO="$(cd "$(dirname "$0")" && pwd)"
ENTRY="7 * * * * cd $REPO/python && $REPO/.venv/bin/python live_daemon.py >> $REPO/data_store/cron.log 2>&1"

if crontab -l 2>/dev/null | grep -q "live_daemon.py"; then
    echo "live_daemon cron entry already installed:"
    crontab -l | grep live_daemon.py
    exit 0
fi

(crontab -l 2>/dev/null; echo "$ENTRY") | crontab -
echo "Installed. The daemon will run hourly at minute :07."
crontab -l | grep live_daemon.py
