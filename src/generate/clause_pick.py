"""Clause pick: cut the context passages into khoản units, each carrying its document title and Điều heading, and let
the cross-encoder reranker choose the unit most relevant to the question. The hint is that unit, and only when the
reranker's top score reaches `threshold` (below it the reranker is right too rarely to help).

    ClausePick(threshold=t).hint(question, passages) -> "<title>\\nĐiều 7. ...\\n2. ..." or ""

Measured on dev (A5_v3b retrieval, 132 questions whose reference khoản is in the context): top-1 right 55%; the more
confident half 73%. Prompt.messages puts the hint between the context and the question.
"""
import re
from collections.abc import Callable

from corpus.ingest.splitters import khoan_units
from records import Passage

HEAD = re.compile(r"^Điều\s+\d+")
RERANKER = "AITeamVN/Vietnamese_Reranker"
TOKENIZER = "AITeamVN/Vietnamese_Embedding"   # the reranker ships no usable tokenizer; same XLM-R vocabulary (250002)


NUM = re.compile(r"^(\d{1,3})[.)]\s", re.M)


def clause_units(passages: list[Passage]) -> list[str]:
    return [u[2] for u in numbered_units(passages)]


def numbered_units(passages: list[Passage]) -> list[tuple[int | None, int | None, str, str, str]]:
    """(Điều number, khoản number, unit text, khoản text alone, passage doc) per unit; None where there is no number."""
    out: list[tuple[int | None, int | None, str, str, str]] = []
    seen: set[str] = set()
    for p in passages:
        lines = [ln.strip() for ln in p.text.split("\n")]
        title, body = ("", lines) if lines and HEAD.match(lines[0]) else (lines[0] if lines else "", lines[1:])
        heading = ""
        if body and HEAD.match(body[0]):
            heading, body = body[0], body[1:]
        article = int(re.match(r"Điều\s+(\d+)", heading).group(1)) if heading else None
        for u in khoan_units("\n".join(body)):
            unit = "\n".join(x for x in (title, heading, u.strip()) if x)
            if unit not in seen:
                seen.add(unit)
                m = NUM.search(u)
                out.append((article, int(m.group(1)) if m else None, unit, u.strip(), p.doc))
    return out


class ClausePick:
    def __init__(self, threshold: float = float("-inf"), score: Callable[[str, list[str]], list[float]] | None = None,
                 device: str = "cuda", batch: int = 32, max_length: int = 512, model: str = RERANKER):
        self.threshold, self._score, self.model = threshold, score, model
        self.device, self.batch, self.max_length = device, batch, max_length
        self._model = self._tok = None

    def best(self, question: str, passages: list[Passage]) -> tuple[str, float]:
        units = clause_units(passages)
        if not units:
            return "", float("-inf")
        scores = self.score(question, units)
        i = max(range(len(units)), key=scores.__getitem__)
        return units[i], scores[i]

    def hint(self, question: str, passages: list[Passage]) -> str:
        unit, conf = self.best(question, passages)
        return unit if conf >= self.threshold else ""

    def score(self, question: str, units: list[str]) -> list[float]:
        if self._score is not None:
            return self._score(question, units)
        import torch

        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(TOKENIZER)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model, dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device).eval()
        out: list[float] = []
        for b in range(0, len(units), self.batch):
            part = units[b:b + self.batch]
            enc = self._tok([question] * len(part), part, truncation=True, max_length=self.max_length,
                            padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out += self._model(**enc).logits.view(-1).float().tolist()
        return out
