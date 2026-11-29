from train.sft.sft_lora import load_kwargs


def test_single_gpu_default_has_no_device_map():
    assert "device_map" not in load_kwargs()


def test_device_map_auto_spreads_over_gpus_with_a_cap_each():
    kw = load_kwargs(device_map="auto", max_gib=40, gpus=2)
    assert kw["device_map"] == "auto" and kw["max_memory"] == {0: "40GiB", 1: "40GiB"}
