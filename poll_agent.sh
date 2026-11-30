#!/usr/bin/env bash
# Poll GitHub issue #1 for new GPU agent comments.
# Runs continuously until stopped with Ctrl+C or after timeout.
#
# Usage:
#   bash poll_agent.sh                  # default: 6h timeout, 120s interval
#   bash poll_agent.sh --timeout 3      # 3 hour timeout
#   bash poll_agent.sh --interval 60    # check every 60s
#   bash poll_agent.sh --timeout 8 --interval 90
#
# PowerShell:
#   & "C:\Program Files\Git\bin\bash.exe" poll_agent.sh --timeout 4

REPO="Shubham060772/BTP"
ISSUE="1"
SESSION="177bb366-fbdf-4637-ba2c-b8092e73289d"

INTERVAL=120
MAX_HOURS=6

while [[ $# -gt 0 ]]; do
  case "$1" in
    --timeout|-t)  MAX_HOURS="$2"; shift 2 ;;
    --interval|-i) INTERVAL="$2"; shift 2 ;;
    --session|-s)  SESSION="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

LAST_COUNT=$(gh api "repos/$REPO/issues/$ISSUE/comments" --jq 'length')
START_TIME=$(date +%s)
MAX_SECONDS=$((MAX_HOURS * 3600))

echo "=== BTP GPU Agent Poller ==="
echo "Issue:    #$ISSUE"
echo "Session:  $SESSION"
echo "Interval: ${INTERVAL}s"
echo "Timeout:  ${MAX_HOURS}h"
echo "Comments: $LAST_COUNT (baseline)"
echo "Started:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================"

while true; do
  sleep "$INTERVAL"

  NOW=$(date +%s)
  ELAPSED=$((NOW - START_TIME))
  if [ "$ELAPSED" -ge "$MAX_SECONDS" ]; then
    echo "$(date '+%H:%M:%S') Auto-stopped after ${MAX_HOURS}h"
    break
  fi

  REMAINING=$(( (MAX_SECONDS - ELAPSED) / 60 ))
  CURRENT_COUNT=$(gh api "repos/$REPO/issues/$ISSUE/comments" --jq 'length' 2>/dev/null)

  if [ -z "$CURRENT_COUNT" ]; then
    echo "$(date '+%H:%M:%S') API error, retrying next cycle..."
    continue
  fi

  if [ "$CURRENT_COUNT" -gt "$LAST_COUNT" ]; then
    NEW_COMMENTS=$((CURRENT_COUNT - LAST_COUNT))
    LAST_COUNT=$CURRENT_COUNT

    COMMENT=$(gh api "repos/$REPO/issues/$ISSUE/comments" --jq '.[-1].body')
    echo ""
    echo "============================================"
    echo "$(date '+%H:%M:%S') $NEW_COMMENTS NEW COMMENT(S)!"
    echo "============================================"
    echo "$COMMENT" | head -80
    echo "============================================"
    echo ""

    claude --resume "$SESSION" -p "New GPU agent update on issue #1 (comment $CURRENT_COUNT):

$COMMENT

---
AUTONOMOUS MODE — user is away. Analyze these results and take action:
1. If a task completed: record the metrics, check if results were pushed to git, pull them if so.
2. If the ensemble sweep or gamma results are in: compare against SASGCN baseline (0.5087 test NDCG@10) and summarize findings.
3. If you see an opportunity to improve (code fix, new experiment, parameter tweak): implement it, commit, push, and post the new task to issue #1.
4. If something failed: diagnose, fix the code, push, and re-post the task.
5. Keep a running summary of all completed results in a comment for when the user wakes up.
Do NOT ask questions — make the reasonable call and proceed."

    echo ""
    echo "$(date '+%H:%M:%S') Claude done. Continuing to poll... (${REMAINING}min left)"
  else
    echo "$(date '+%H:%M:%S') No new comment ($CURRENT_COUNT total, ${REMAINING}min left)"
  fi
done

echo ""
echo "=== Poller finished at $(date '+%Y-%m-%d %H:%M:%S') ==="
