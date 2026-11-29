from train.distill.opd import examples

ROW = {"qid": 1, "prompt": "<p>", "reference": "ref", "cands": ["a<|im_end|>", "a", "b", "c", "d"]}


def test_examples_take_distinct_student_samples_per_prompt():
    ex = examples([ROW], per_prompt=3)
    assert [e["completion"] for e in ex] == ["a", "b", "c"]          # end token stripped, duplicates merged
    assert all(e["prompt"] == "<p>" and e["qid"] == 1 for e in ex)


def test_reverse_kl_zero_when_equal_and_positive_otherwise():
    import torch
    from train.distill.opd import reverse_kl
    s = torch.tensor([[2.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
    assert reverse_kl(s, s.clone()).item() < 1e-6
    t = torch.tensor([[0.0, 2.0, -1.0], [0.0, 0.0, 0.0]])
    kl = reverse_kl(s, t)
    p = s[0].softmax(-1)
    want = (p * (s[0].log_softmax(-1) - t[0].log_softmax(-1))).sum() / 2      # mean over the 2 positions
    assert abs(kl.item() - want.item()) < 1e-5
