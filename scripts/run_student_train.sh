#!/usr/bin/env bash
# Launch DDP student training fully detached.
#
# Usage:
#   bash scripts/run_student_train.sh                # default: 4 GPUs
#   bash scripts/run_student_train.sh 2              # 2 GPUs
#   bash scripts/run_student_train.sh 4 configs/distillation/distill.yaml
#
# Survives parent shell exit via setsid + nohup. Heartbeat at
# logs/student_train/heartbeat.

set -u

N_GPUS="${1:-4}"
CONFIG="${2:-configs/distillation/distill.yaml}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="logs/student_train"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/train.log"
HEARTBEAT="$LOG_DIR/heartbeat"

# Pick a free TCP port for torchrun's rendezvous.
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')

echo "Launching student DDP training (detached)"
echo "  repo:      $REPO_ROOT"
echo "  config:    $CONFIG"
echo "  n_gpus:    $N_GPUS"
echo "  log:       $LOG"
echo "  heartbeat: $HEARTBEAT"
echo "  port:      $PORT"

setsid nohup bash -c "
  source '$REPO_ROOT/.venv/bin/activate'
  PYTHONUNBUFFERED=1 torchrun \
    --standalone --nproc_per_node=$N_GPUS --master_port=$PORT \
    '$REPO_ROOT/scripts/train_student.py' \
    --config '$REPO_ROOT/$CONFIG'
" > "$LOG" 2>&1 < /dev/null &
TRAIN_PID=$!
disown
echo "Trainer PID: $TRAIN_PID"

# Heartbeat: while the trainer is alive, touch the heartbeat file every 30s.
setsid nohup bash -c '
  pid='"$TRAIN_PID"'
  while kill -0 "$pid" 2>/dev/null; do
    date -Iseconds > "'"$HEARTBEAT"'"
    sleep 30
  done
' > /dev/null 2>&1 < /dev/null &
disown

echo ""
echo "Monitor with:"
echo "  watch -n 30 'stat -c %y \"$HEARTBEAT\" 2>/dev/null; tail -n 5 $LOG'"
