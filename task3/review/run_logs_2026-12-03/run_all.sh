set -e
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
PY=venv/Scripts/python.exe
CK="C:/Users/thoai/Downloads/model.pt"
TOK=task3/runs/baseline/tokenizer
TESTS="task3/data/test.jsonl task3/data/test_compositional.jsonl task3/review/human_test.jsonl task3/review/ai_challenge.jsonl"
echo "=== W2 epochs_1 train $(date)"
$PY -u task3/train.py --checkpoint "$CK" --tokenizer $TOK --device cuda --epochs 1 --batch-size 4 --seed 24 --lr 5e-5 --output task3/runs/epochs_1
echo "=== W2 lr_1e4 train $(date)"
$PY -u task3/train.py --checkpoint "$CK" --tokenizer $TOK --device cuda --epochs 3 --batch-size 4 --seed 24 --lr 1e-4 --output task3/runs/lr_1e4
for r in epochs_1 lr_1e4; do
  echo "=== W2 $r eval $(date)"
  $PY -u task3/train.py --mode evaluate --checkpoint task3/runs/$r/best.pt --tokenizer task3/runs/$r/tokenizer --device cuda --evaluation-files $TESTS --output task3/runs/${r}_eval
  $PY task3/score_predictions.py task3/runs/${r}_eval --splits test test_compositional human_test ai_challenge
done
echo "=== W1 start $(date)"
$PY -u task3/run_data_size_experiment.py
echo "=== ALL DONE $(date)"
