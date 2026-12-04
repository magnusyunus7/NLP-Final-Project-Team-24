#!/usr/bin/env bash
# Start (or resume) the GPT-2 XL + label-words run with the most trainable layers that SAFELY fit.
#
#   bash run_xl.sh          # probe memory, pick settings, start training in the background
#   bash run_xl.sh resume   # resume with exactly the settings chosen before
#
# Other runs get their own name, folders and log, e.g. the debiased run:
#   RUN_NAME=debias EXTRA="DEBIAS=poe" bash run_xl.sh
#   RUN_NAME=debias bash run_xl.sh resume
#
# How it picks: for FREEZE_LAYERS in 16, 24, 32 (most trained layers first) it runs ONE training
# step on the longest examples in the training set (worst case for memory) and takes the first
# setting whose peak memory leaves at least $MARGIN_GB free. Nothing else may use the GPU meanwhile.
set -u
cd ~/NLP-Final-Project-Team-24 || exit 1
RUN_NAME=${RUN_NAME:-words}
EXTRA=${EXTRA:-}
CONF=xl_run_config$([ "$RUN_NAME" = words ] || echo "_$RUN_NAME").env
LOG=train_log_xl_${RUN_NAME}.txt
CKPT_DIR=checkpoint_xl_${RUN_NAME}
MARGIN_GB=${MARGIN_GB:-2.5}
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if pgrep -f "python[0-9.]* .*task2_train\.py" >/dev/null; then
  echo "A task2_train.py run is already going in this session:"; pgrep -af "task2_train\.py"; exit 1
fi

free_gb() { python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'{f/1e9:.2f}')"; }

if [ "${1:-}" = "resume" ]; then
  [ -f "$CONF" ] || { echo "No $CONF: start this run first (without 'resume')."; exit 1; }
  echo "Resuming with: $(cat $CONF)"
  echo "Free GPU memory now: $(free_gb) GB"
  python -c "import sys,torch; f,_=torch.cuda.mem_get_info(); sys.exit(0 if f/1e9 >= 21 else 1)" || {
    echo "Less than 21 GB free: is another job or a just-killed process still holding the GPU? Wait and retry."; exit 1; }
  env $(cat $CONF) nohup python task2_train.py >> "$LOG" 2>&1 &
  echo "Started (PID $!). Watch: tail -f $LOG"; exit 0
fi

[ -d "$CKPT_DIR" ] && { echo "$CKPT_DIR/ exists: use 'RUN_NAME=$RUN_NAME bash run_xl.sh resume', or move it away to start fresh."; exit 1; }

BASE="MODEL_SIZE=gpt2-xl RUN=$RUN_NAME LABELS=words GRAD_CKPT=1 AMP_CACHE=0 BATCH_SIZE=16 $EXTRA"
FREE=$(free_gb)
echo "Free GPU memory before probing: $FREE GB (need peak + ${MARGIN_GB} GB margin)"

CHOSEN=""
for F in 16 24 32; do
  echo "--- probing FREEZE_LAYERS=$F (trains top $((48 - F)) of 48 layers; ~2-3 min) ..."
  OUT=$(env $BASE FREEZE_LAYERS=$F PROBE=1 RUN=probe python task2_train.py 2>&1)
  LINE=$(echo "$OUT" | grep PROBE_RESULT)
  if [ -z "$LINE" ]; then
    echo "    did not fit (crashed: $(echo "$OUT" | grep -iE "error|out of memory" | tail -1 | cut -c1-120))"
    continue
  fi
  PEAK=$(echo "$LINE" | sed -E 's/.*peak_gb=([0-9.]+).*/\1/')
  echo "    $LINE"
  if python -c "import sys; sys.exit(0 if $PEAK + $MARGIN_GB <= $FREE else 1)"; then
    CHOSEN=$F; echo "    -> fits with margin: using FREEZE_LAYERS=$F"; break
  else
    echo "    -> peak $PEAK GB + margin > free $FREE GB: too tight"
  fi
done
rm -rf checkpoint_probe best_model_probe test_predictions_en_probe.csv 2>/dev/null

if [ -z "$CHOSEN" ]; then
  echo "Nothing fits safely right now. Is someone else using the GPU? (free was $FREE GB)"; exit 1
fi

echo "$BASE FREEZE_LAYERS=$CHOSEN LR=3e-5 EPOCHS=3 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=3" > "$CONF"
# The probe processes have exited, but the GPU can take a few seconds to release their memory.
# Wait until it is (almost) all free again before starting, or the first optimizer step can OOM.
wait_for_free() {
  local want=$1
  for i in $(seq 1 60); do
    python -c "import sys,torch; f,_=torch.cuda.mem_get_info(); sys.exit(0 if f/1e9 >= $want else 1)" && return 0
    sleep 3
  done
  echo "GPU memory did not free up within 3 min (want $want GB). Check: nvidia-smi"; return 1
}
wait_for_free "$(python -c "print(round($FREE - 1, 2))")" || exit 1
echo "Starting real run with: $(cat $CONF)"
env $(cat $CONF) nohup python task2_train.py > "$LOG" 2>&1 &
echo "Started (PID $!). Watch: tail -f $LOG"
echo "If it stops for any reason, continue with:  RUN_NAME=$RUN_NAME bash run_xl.sh resume"