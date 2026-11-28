from types import SimpleNamespace

from records import Passage
from train.sft.sft_data import SFTData


def test_rows_get_the_clause_hint_of_their_own_context_and_it_is_computed_once():
    calls = []

    class Pick:
        def hint(self, q, ps):
            calls.append(q)
            return "Điều 7. X\n2. Hai" if ps[0].pid == "a" else ""

    d = SFTData(SimpleNamespace(), "t", hint=Pick())
    a, b = [Passage("a", "d", "t")], [Passage("b", "d", "t")]
    assert d.hint_for("q", a) == "Điều 7. X\n2. Hai"
    assert d.hint_for("q", a) == "Điều 7. X\n2. Hai" and calls == ["q"]
    assert d.hint_for("q", b) == ""
    assert SFTData(SimpleNamespace(), "t").hint_for("q", a) == ""


def test_clause_context_replaces_the_articles_by_their_top_units():
    class Pick:
        def score(self, q, units):
            return [len(u) for u in units]   # longest first

    d = SFTData(SimpleNamespace(), "t", clause_context=2, hint=None, clause_pick=Pick())
    ctx = [Passage("a", "d", "Luật A\nĐiều 5. X\n1. một\n2. hai hai hai\n3. ba ba")]
    out = d.clause_ctx("q", ctx)
    assert [p.text for p in out] == ["Luật A\nĐiều 5. X\n2. hai hai hai", "Luật A\nĐiều 5. X\n3. ba ba"]
    assert SFTData(SimpleNamespace(), "t").clause_ctx("q", ctx) == ctx
