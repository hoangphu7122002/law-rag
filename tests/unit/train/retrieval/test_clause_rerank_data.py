from corpus.keys import stem_key
from records import Passage
from train.retrieval.clause_rerank_data import clause_group

P = [Passage("a", "d1", "Luật A\nĐiều 5. Tên\n1. Một.\n2. Hai."),
     Passage("b", "d2", "Luật B\nĐiều 9. Khác\n1. Chín một.\n2. Chín hai.")]


def test_positive_is_the_referenced_khoan_and_the_rest_of_the_context_are_negatives():
    g = clause_group("q?", "Theo khoản 2 Điều 5 Luật A thì ...", P)
    assert g["query"] == "q?"
    assert g["pos"] == ["Luật A\nĐiều 5. Tên\n2. Hai."]
    assert set(g["neg"]) == {"Luật A\nĐiều 5. Tên\n1. Một.", "Luật B\nĐiều 9. Khác\n1. Chín một.", "Luật B\nĐiều 9. Khác\n2. Chín hai."}


def test_no_group_when_the_reference_names_no_khoan_or_it_is_missing_or_ambiguous():
    assert clause_group("q", "Theo Điều 5 Luật A", P) is None
    assert clause_group("q", "khoản 3 Điều 5", P) is None
    twin = P + [Passage("c", "d3", "Luật C\nĐiều 5. Trùng\n1. x\n2. y")]
    assert clause_group("q", "khoản 2 Điều 5", twin) is None


def test_same_article_number_in_two_documents_is_resolved_by_the_gold_documents():
    twin = P + [Passage("c", "d3", "Luật C\nĐiều 5. Trùng\n1. x\n2. y")]
    g = clause_group("q", "khoản 2 Điều 5", twin, gold_docs=frozenset({stem_key("d3")}))   # gold docs are law keys
    assert g["pos"] == ["Luật C\nĐiều 5. Trùng\n2. y"]


def test_silver_positive_is_the_unit_the_reference_quotes_when_no_khoan_is_named():
    ps = [Passage("a", "d1", "Luật A\nĐiều 5. Tên\n1. người lao động được nghỉ mười hai ngày mỗi năm.\n2. người sử dụng lao động phải trả lương.")]
    ref = "Theo quy định, người lao động được nghỉ mười hai ngày mỗi năm."
    g = clause_group("q", ref, ps, silver=0.8)
    assert g["pos"] == ["Luật A\nĐiều 5. Tên\n1. người lao động được nghỉ mười hai ngày mỗi năm."] and g["label"] == "silver"
    assert clause_group("q", "Không liên quan gì cả.", ps, silver=0.8) is None
    assert clause_group("q", ref, ps) is None   # silver off by default
