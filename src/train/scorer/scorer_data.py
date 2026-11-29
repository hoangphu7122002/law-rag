"""Training groups for the sample scorer ("decision model"): per question, the generator prompt (with its context), the
distinct candidate answers and each one's ROUGE-L against the reference. Groups whose candidates all score alike carry no
ranking signal and are dropped.

    groups([{"qid", "prompt", "reference", "cands": [...]}, ...]) -> [{"qid", "prompt", "cands", "scores"}, ...]
"""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("metrics", Path(__file__).resolve().parents[2] / "evaluate" / "metrics.py")
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
rouge_l_score = _m.rouge_l_score   # loaded by path: the box's train_env has numpy but not the package's other deps

END = "<|im_end|>"


def groups(rows: list[dict], min_spread: float = 0.02) -> list[dict]:
    out = []
    for r in rows:
        cands = list(dict.fromkeys(c.replace(END, "").strip() for c in r["cands"]))
        scores = [rouge_l_score(c, r["reference"]) for c in cands]
        if len(cands) > 1 and max(scores) - min(scores) >= min_spread:
            out.append({"qid": r["qid"], "prompt": r["prompt"], "cands": cands, "scores": scores})
    return out


def listwise_target(scores: list[float], temp: float = 0.05) -> list[float]:
    """ListNet target: softmax of ROUGE-L / temp (the scorer's softmax over candidates is trained towards it)."""
    import math

    m = max(scores)
    e = [math.exp((s - m) / temp) for s in scores]
    z = sum(e)
    return [x / z for x in e]


def judge_text(prompt: str, cand: str) -> str:
    """What the scorer reads: the generator prompt (context included) followed by the closed answer turn; the score is
    taken at the last token."""
    return prompt + cand + END


def mbr_index(cands: list[str]) -> int:
    """Index of the minimum-Bayes-risk candidate (highest summed ROUGE-L to the others), as Generator.mbr_pick."""
    if len(cands) == 1:
        return 0
    score = [sum(rouge_l_score(a, b) for j, b in enumerate(cands) if j != i) for i, a in enumerate(cands)]
    return max(range(len(cands)), key=score.__getitem__)
