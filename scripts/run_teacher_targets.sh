#!/usr/bin/env bash
# Launch sharded teacher target generation, fully detached.
#
# Usage:
#   bash scripts/run_teacher_targets.sh train 4   # all 4 GPUs, train split
#   bash scripts/run_teacher_targets.sh val   4   # all 4 GPUs, val   split
#
# Each shard runs as a daemon via `setsid` so it survives parent shell exit
# (SIGHUP / Cursor background-shell cleanup). A heartbeat file is updated
# every 30 s by a watcher process so liveness is easy to verify with `stat`.

set -u

SPLIT="${1:-train}"
N_SHARDS="${2:-4}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="logs/teacher_targets"
OUT_DIR="checkpoints/teacher_r64_e5_targets"
mkdir -p "$LOG_DIR" "$OUT_DIR"

HEARTBEAT="$LOG_DIR/${SPLIT}.heartbeat"

echo "Launching $N_SHARDS shards for split=$SPLIT (detached)"
echo "  repo:      $REPO_ROOT"
echo "  log dir:   $LOG_DIR"
echo "  out dir:   $OUT_DIR"
echo "  heartbeat: $HEARTBEAT"

PIDS=()
for i in $(seq 0 $((N_SHARDS - 1))); do
  OUT="$OUT_DIR/${SPLIT}.shard${i}_of_${N_SHARDS}.npz"
  LOG="$LOG_DIR/${SPLIT}.shard${i}_of_${N_SHARDS}.log"
  echo "  shard $i -> GPU $i, out=$OUT, log=$LOG"
  setsid nohup bash -c "
    source '$REPO_ROOT/.venv/bin/activate'
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$i python -u \
      '$REPO_ROOT/scripts/generate_teacher_targets.py' \
      --config '$REPO_ROOT/configs/distillation/distill.yaml' \
      --split $SPLIT --gpu 0 \
      --shard-index $i --shard-count $N_SHARDS \
      --output '$OUT'
  " > "$LOG" 2>&1 < /dev/null &
  PIDS+=("$!")
  disown
done

echo "Worker PIDs: ${PIDS[*]}"

# Heartbeat: while any worker is alive, touch the heartbeat file every 30 s.
setsid nohup bash -c '
  pids="'"${PIDS[*]}"'"
  while :; do
    alive=0
    for p in $pids; do
      if kill -0 "$p" 2>/dev/null; then alive=$((alive+1)); fi
    done
    if [ "$alive" = "0" ]; then exit 0; fi
    date -Iseconds > "'"$HEARTBEAT"'"
    sleep 30
  done
' > /dev/null 2>&1 < /dev/null &
disown

echo "Heartbeat watcher launched (PID $!)"
echo ""
echo "Monitor with:"
echo "  watch -n 30 'stat -c %y \"$HEARTBEAT\" 2>/dev/null; tail -n 1 $LOG_DIR/${SPLIT}.shard*.log'"
