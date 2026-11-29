"""Train the sample scorer ("decision model"): LoRA on a Qwen3.5 base + a linear head on the last token's hidden state of
judge_text(prompt, candidate). Loss: ListNet over each question's candidates (target = softmax(ROUGE-L / temp)).
Run in the box's train_env:

    python src/train/scorer/scorer_train.py --data data/train/pref_dpoa2/cands.jsonl --base Qwen/Qwen3.5-0.8B \
        --out data/models/scorer_v0 [--limit 32] [--holdout 0.1]

Prints, on the held-out groups: mean ROUGE-L of the first candidate (greedy), of the MBR pick, of the scorer pick and the oracle.
Saves the adapter (peft) + head.pt + scorer.json in --out. SampleScorer below loads them for inference.
"""
import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from train.scorer.scorer_data import groups, judge_text, listwise_target, mbr_index  # noqa: E402


def _groups_chunk(rows):
    return groups(rows)


def load_groups(paths: list[str], limit: int = 0) -> list[dict]:
    rows = [json.loads(l) for p in paths for l in open(p, encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    chunks = [rows[i::24] for i in range(24)]
    with Pool(24) as pool:
        return [g for part in pool.map(_groups_chunk, chunks) for g in part]


class SampleScorer:
    def __init__(self, path: str, device: str = "cuda", max_len: int = 6144):
        import torch
        from peft import PeftModel

        meta = json.load(open(Path(path) / "scorer.json"))
        self.tok, base = _load_base(meta["base"])
        self.model = PeftModel.from_pretrained(base, path).to(device).eval()
        self.head = torch.nn.Linear(meta["hidden"], 1).to(device)
        self.head.load_state_dict(torch.load(Path(path) / "head.pt", map_location=device))
        self.device, self.max_len = device, max_len

    def score(self, prompt: str, cands: list[str]) -> list[float]:
        import torch

        with torch.no_grad():
            return [float(_score(self.model, self.head, self.tok, judge_text(prompt, c), self.device, self.max_len)) for c in cands]


def _load_base(base: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    Model = AutoModelForImageTextToText if hasattr(AutoConfig.from_pretrained(base), "vision_config") else AutoModelForCausalLM
    return tok, Model.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")


def _score(model, head, tok, text: str, device: str, max_len: int):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, -max_len:].to(device)   # keep the answer end
    h = model(input_ids=ids, output_hidden_states=True).hidden_states[-1][:, -1]
    return head(h.float()).squeeze()


def evaluate(scorer_fn, gs: list[dict]) -> dict:
    first, mbr, pick, oracle = [], [], [], []
    for g in gs:
        s = scorer_fn(g)
        first.append(g["scores"][0]); oracle.append(max(g["scores"]))
        pick.append(g["scores"][max(range(len(s)), key=s.__getitem__)])
        mbr.append(g["scores"][mbr_index(g["cands"])])
    n = len(gs)
    return {"n": n, "first": sum(first) / n, "mbr": sum(mbr) / n, "scorer": sum(pick) / n, "oracle": sum(oracle) / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model

    random.seed(a.seed); torch.manual_seed(a.seed)
    gs = load_groups(a.data, a.limit)
    qids = sorted({g["qid"] for g in gs}); random.shuffle(qids)
    held = set(qids[: int(len(qids) * a.holdout)])
    train, val = [g for g in gs if g["qid"] not in held], [g for g in gs if g["qid"] in held]
    print(f"groups train {len(train)} val {len(val)}", flush=True)

    tok, base = _load_base(a.base)
    hidden = base.config.get_text_config().hidden_size
    lora = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, bias="none", target_modules="all-linear",
                      exclude_modules=r".*(visual|vision|lm_head).*")
    model = get_peft_model(base, lora).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    head = torch.nn.Linear(hidden, 1).cuda()
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * len(train) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / max(steps, 1)))

    model.train(); t0 = time.time(); step = 0; run = 0.0
    for ep in range(a.epochs):
        random.shuffle(train)
        for i, g in enumerate(train):
            s = torch.stack([_score(model, head, tok, judge_text(g["prompt"], c), "cuda", a.max_len) for c in g["cands"]])
            target = torch.tensor(listwise_target(g["scores"], a.temp), device="cuda")
            loss = -(target * torch.log_softmax(s, 0)).sum() / a.accum
            loss.backward(); run += loss.item()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    print(f"ep {ep} step {step}/{steps} loss {run / 10:.4f} {time.time() - t0:.0f}s", flush=True); run = 0.0

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out); torch.save(head.state_dict(), out / "head.pt")
    json.dump({"base": a.base, "hidden": hidden, "temp": a.temp, "data": a.data}, open(out / "scorer.json", "w"))
    model.eval()
    with torch.no_grad():
        res = evaluate(lambda g: [float(_score(model, head, tok, judge_text(g["prompt"], c), "cuda", a.max_len)) for c in g["cands"]], val)
    print("val", json.dumps(res), flush=True)
    json.dump(res, open(out / "val.json", "w"))


if __name__ == "__main__":
    main()
