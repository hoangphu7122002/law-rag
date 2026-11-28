"""Khoản-level reranker data: for each train question whose reference names "khoản K Điều N", the unit of that
khoản in the question's retrieved context is the positive and every other unit of the context a hard negative
(units = generate.clause_pick.numbered_units: document title + Điều heading + khoản). Questions whose khoản is not in
the context, or matches more than one unit (same Điều number in two documents), are skipped.

    PYTHONPATH=src python -m train.retrieval.clause_rerank_data configs/exp/A3_Q3.yaml --name crr_v0
    -> data/train/crr_v0/{train.jsonl, val.jsonl, report.json}   (format of train.retrieval.rerank_data / rerank_ft.py)
"""
import argparse
import json
import re
from pathlib import Path

from corpus.keys import stem_key
from evaluate.metrics import normalize_text
from generate.clause_pick import numbered_units
from records import Passage

KD = re.compile(r"khoản\s+(\d+)\s+Điều\s+(\d+)", re.I)
OUT = Path("data/train")


def coverage(unit: str, reference: str) -> float:
    """Share of the unit's words that the reference quotes in order (LCS / unit length)."""
    a, b = normalize_text(unit).split(), normalize_text(reference).split()
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1] / len(a)


def clause_group(question: str, reference: str, passages: list[Passage], gold_docs: frozenset = frozenset(),
                 silver: float = 0.0) -> dict | None:
    """Explicit label: the unit of the "khoản K Điều N" the reference names (several documents with that Điều: the
    gold document's). Silver label (silver > 0, no explicit one): the unit the reference quotes best, if at least
    `silver` of its words (and at least 8 words) appear in order in the reference."""
    units = numbered_units(passages)
    pos, label = [], "explicit"
    m = KD.search(reference)
    if m:
        k, n = int(m.group(1)), int(m.group(2))
        hits = [u for u in units if u[0] == n and u[1] == k]
        if len(hits) > 1 and gold_docs:
            hits = [u for u in hits if stem_key(u[4]) in gold_docs]
        pos = [hits[0][2]] if len(hits) == 1 else []
    if not pos and silver > 0:
        scored = [(coverage(u[3], reference), u[2]) for u in units if len(u[3].split()) >= 8]
        if scored:
            c, best = max(scored)
            if c >= silver:
                pos, label = [best], "silver"
    if not pos:
        return None
    return {"query": question, "pos": pos, "neg": [u[2] for u in units if u[2] != pos[0]], "label": label}


def main() -> None:
    from config import load
    from corpus.decontam import Decontam
    from corpus.gold import GoldSet
    from corpus.qa import QASet
    from retrieve import Retrieval

    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--name", required=True)
    ap.add_argument("--k", type=int, default=10, help="context size for train groups (val uses the config's k)")
    ap.add_argument("--silver", type=float, default=0.0, help="train only: silver positives (unit the reference quotes) at this coverage; 0 = off")
    a = ap.parse_args()
    cfg = load(a.exp)
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for split, k in (("train", a.k), ("dev", cfg.retrieve.k)):
        qs, rep = Decontam().filter(QASet().load(split))
        top = Retrieval(cfg.model_copy(update={"retrieve": cfg.retrieve.model_copy(update={"k": k})})).run(qs)   # cached
        gold = GoldSet().load()
        sv = a.silver if split == "train" else 0.0   # val keeps explicit labels only
        rows = [g for q in qs if (g := clause_group(q.text, q.answer, top.get(q.qid, [])[:k],
                                                    gold[q.qid].docs if q.qid in gold else frozenset(), sv))]
        if split == "dev":   # rerank_ft evaluator format
            rows = [{"query": g["query"], "pos": g["pos"], "docs": g["pos"] + g["neg"]} for g in rows]
        name = "train" if split == "train" else "val"
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        report[name] = {"questions": len(qs), "groups": len(rows), "k": k, "silver": sum(r.get("label") == "silver" for r in rows) if split == "train" else 0}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(report)


if __name__ == "__main__":
    main()
