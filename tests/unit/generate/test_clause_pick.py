from generate.clause_pick import ClausePick, clause_units
from records import Passage

P = [Passage("a", "50_2024_TT-NHNN", "Thông tư 50/2024\nĐiều 7. Phần mềm\n1. Một.\n2. Hai:\na) điểm a;\nb) điểm b."),
     Passage("b", "x", "Luật Y\nĐiều 3. Giải thích\nNội dung không đánh số.")]


def test_every_unit_carries_its_document_title_and_article_heading():
    assert clause_units(P) == [
        "Thông tư 50/2024\nĐiều 7. Phần mềm\n1. Một.",
        "Thông tư 50/2024\nĐiều 7. Phần mềm\n2. Hai:\na) điểm a;\nb) điểm b.",
        "Luật Y\nĐiều 3. Giải thích\nNội dung không đánh số.",
    ]


def test_hint_is_the_top_unit_only_when_the_reranker_is_confident():
    score = lambda q, units: [len(u) for u in units]   # noqa: E731  longest unit wins
    best = "Thông tư 50/2024\nĐiều 7. Phần mềm\n2. Hai:\na) điểm a;\nb) điểm b."
    assert ClausePick(threshold=10, score=score).hint("q", P) == best
    assert ClausePick(threshold=10_000, score=score).hint("q", P) == ""
    assert ClausePick(score=score).best("q", []) == ("", float("-inf"))
