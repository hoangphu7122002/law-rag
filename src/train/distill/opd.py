"""On-policy distillation (pure parts): student samples to distil on, and the per-token reverse KL to the teacher."""
END = "<|im_end|>"


def examples(rows: list[dict], per_prompt: int = 4) -> list[dict]:
    """Distinct student samples per prompt (cands from the student itself = on-policy at step 0)."""
    out = []
    for r in rows:
        cands = list(dict.fromkeys(c.replace(END, "").strip() for c in r["cands"]))[:per_prompt]
        out += [{"qid": r["qid"], "prompt": r["prompt"], "completion": c} for c in cands if c]
    return out


def reverse_kl(student_logits, teacher_logits):
    """Mean over positions of KL(student || teacher) over the full vocabulary (mode-seeking: the student is pushed
    away from tokens the teacher finds unlikely, on the student's own samples)."""
    ls = student_logits.float().log_softmax(-1)
    lt = teacher_logits.float().log_softmax(-1)
    return (ls.exp() * (ls - lt)).sum(-1).mean()
