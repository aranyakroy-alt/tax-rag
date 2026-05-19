#!/usr/bin/env zsh
# scripts/build_index.sh
# ----------------------
# Run corpus.embedder in the background with:
#   - nohup  → survives terminal close
#   - caffeinate → prevents Mac sleep
#   - timestamped log file → full output preserved

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_FILE="$SCRIPT_DIR/logs/embedder_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$SCRIPT_DIR/logs"

echo "Starting embedder..."
echo "Log: $LOG_FILE"
echo "Monitor with:  tail -f $LOG_FILE"
echo ""

# Activate venv and run — nohup keeps it alive after terminal close
# caffeinate -i prevents Mac from sleeping
cd "$SCRIPT_DIR" && \
  source venv/bin/activate && \
  nohup caffeinate -i python3 -m corpus.embedder > "$LOG_FILE" 2>&1 &

PID=$!
echo "PID: $PID  (kill with: kill $PID)"
echo "$PID" > "$SCRIPT_DIR/logs/embedder.pid"
