from train.scorer.scorer_data import groups

REF = "Căn cứ tại khoản 2 Điều 5 Luật Ngân hàng quy định mức phạt tiền đối với hành vi vi phạm."


def row(cands, qid=1):
    return {"qid": qid, "prompt": "<prompt>", "reference": REF, "cands": cands}


def test_group_scores_each_candidate_against_reference():
    g = groups([row([REF + "<|im_end|>", "Điều 9 khác hẳn."])])[0]
    assert g["qid"] == 1 and g["prompt"] == "<prompt>"
    assert g["cands"] == [REF, "Điều 9 khác hẳn."]          # end token stripped
    assert g["scores"][0] == 1.0 and g["scores"][1] < 0.5


def test_duplicates_merged_and_flat_groups_dropped():
    g = groups([row([REF, REF, "Điều 9 khác hẳn."]), row([REF, REF], qid=2)])
    assert len(g) == 1 and g[0]["cands"] == [REF, "Điều 9 khác hẳn."]


def test_listwise_target_prefers_higher_rouge_and_sums_to_one():
    from train.scorer.scorer_data import listwise_target
    t = listwise_target([0.9, 0.5, 0.5], temp=0.1)
    assert abs(sum(t) - 1) < 1e-9 and t[0] > t[1] == t[2]
    assert listwise_target([0.9, 0.5], temp=0.01)[0] > 0.99     # sharp temperature -> nearly one-hot


def test_judge_text_closes_the_answer_turn():
    from train.scorer.scorer_data import judge_text
    assert judge_text("<p>", "đáp án") == "<p>đáp án<|im_end|>"


def test_mbr_index_matches_generator_pick():
    from generate.generator import Generator
    from train.scorer.scorer_data import mbr_index
    c = ["a b c d", "a b c e", "x y z", "a b c d e"]
    assert c[mbr_index(c)] == Generator.mbr_pick(c)
