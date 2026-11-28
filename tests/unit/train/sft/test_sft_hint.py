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
