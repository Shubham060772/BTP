#!/usr/bin/env bash
# Poll GitHub issue #1 for new GPU agent comments.
# Runs continuously until stopped with Ctrl+C or after MAX_HOURS.
#
# Usage (Git Bash or Linux):
#   bash poll_agent.sh
#
# Usage (PowerShell):
#   & "C:\Program Files\Git\bin\bash.exe" poll_agent.sh

REPO="Shubham060772/BTP"
ISSUE="1"
SESSION="177bb366-fbdf-4637-ba2c-b8092e73289d"
INTERVAL=120        # seconds between checks
MAX_HOURS=6         # auto-stop after this many hours

LAST_COUNT=$(gh api "repos/$REPO/issues/$ISSUE/comments" --jq 'length')
START_TIME=$(date +%s)
echo "Watching issue #$ISSUE (current comments: $LAST_COUNT)"
echo "Polling every ${INTERVAL}s, auto-stop after ${MAX_HOURS}h. Ctrl+C to stop."

while true; do
  sleep "$INTERVAL"

  # Auto-stop after MAX_HOURS
  NOW=$(date +%s)
  ELAPSED=$(( (NOW - START_TIME) / 3600 ))
  if [ "$ELAPSED" -ge "$MAX_HOURS" ]; then
    echo "$(date '+%H:%M:%S') Auto-stopped after ${MAX_HOURS}h"
    break
  fi

  CURRENT_COUNT=$(gh api "repos/$REPO/issues/$ISSUE/comments" --jq 'length')

  if [ "$CURRENT_COUNT" -gt "$LAST_COUNT" ]; then
    LAST_COUNT=$CURRENT_COUNT
    COMMENT=$(gh api "repos/$REPO/issues/$ISSUE/comments" --jq '.[-1].body')
    echo ""
    echo "============================================"
    echo "$(date '+%H:%M:%S') NEW COMMENT DETECTED!"
    echo "============================================"
    echo "$COMMENT" | head -60
    echo "============================================"
    echo ""

    # Resume Claude session with the new results
    claude --resume "$SESSION" -p "New GPU agent comment on issue #1: $COMMENT — Analyze these results."

    echo ""
    echo "Claude session done. Continuing to poll..."
  else
    echo "$(date '+%H:%M:%S') No new comment ($CURRENT_COUNT total)"
  fi
done
