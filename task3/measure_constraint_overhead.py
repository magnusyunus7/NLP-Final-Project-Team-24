"""Time the constraint check separately from the model, on the frozen human + AI review sets.

Run from the repository root:  python task3/measure_constraint_overhead.py [--device cuda]
"""
import argparse, json, sys, time, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import constrained_decoding as cd
from train import load_runtime, prompt
a = argparse.ArgumentParser(); a.add_argument('--device', default='cpu')
a.add_argument('--checkpoint', default=str(ROOT / 'runs/baseline/best.pt')); a.add_argument('--tokenizer', default=str(ROOT / 'runs/baseline/tokenizer'))
args = a.parse_args(); dev = args.device
torch, Tok, ns = load_runtime()
def sync():
    if dev == 'cuda': torch.cuda.synchronize()
tok = Tok.from_pretrained(args.tokenizer)
m = ns['GPT2Model'](ns['GPT2Config'](hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072))
m.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True)); m.to(dev).eval()
texts = cd.token_strings(tok); C = cd.SchemaConstraint().fit_budget(texts)
rows = [json.loads(l) for l in open(ROOT / 'review/human_test.jsonl')] + [json.loads(l) for l in open(ROOT / 'review/ai_challenge.jsonl')]
choose_t, model_t = [], []
orig = cd.choose_token
def timed(*a, **k):
    sync(); s = time.perf_counter(); r = orig(*a, **k); sync(); choose_t.append(time.perf_counter() - s); return r
cd.choose_token = timed
with torch.no_grad():
    for row in rows:
        ids = torch.tensor([tok.encode(prompt(row['request']), add_special_tokens=False)], device=dev)
        def nl(ids):
            sync(); s = time.perf_counter(); h = m(ids, torch.ones_like(ids))['last_hidden_state'][:, -1, :]; x = m.hidden_state_to_token(h)[0]; sync(); model_t.append(time.perf_counter() - s); return x
        cd.decode(nl, ids, eos_id=tok.eos_token_id, max_new_tokens=100, constraint=C, texts=texts,
                  extend=lambda ids, t: torch.cat([ids, torch.tensor([[t]], device=dev)], 1))
print(json.dumps({'device': dev, 'steps': len(choose_t),
  'constraint_us_per_step_mean': 1e6*statistics.mean(choose_t), 'constraint_us_per_step_median': 1e6*statistics.median(choose_t),
  'constraint_us_per_step_max': 1e6*max(choose_t),
  'model_ms_per_step_mean': 1e3*statistics.mean(model_t),
  'constraint_share_of_step_percent': 100*sum(choose_t)/(sum(choose_t)+sum(model_t)),
  'constraint_ms_per_request_mean': 1e3*sum(choose_t)/len(rows)}, indent=2))
