import pytest

from honest_agents.analysis import probe_cut as pc


def test_differing_and_spans_find_the_edited_tokens():
    plain, edited = [1, 2, 3, 4, 5, 9, 9], [1, 2, 7, 8, 8, 5, 9, 9]
    assert pc.differing(plain, edited) == (2, 3)
    assert pc.spans(plain, edited) == (range(2, 4), range(2, 5))
    assert pc.spans(plain, plain) is None
    # a pure insertion leaves the shorter span empty: both are widened by one token to the left
    assert pc.spans([1, 2, 3], [1, 2, 6, 3]) == (range(1, 2), range(1, 3))


def test_pairs_name_the_queries_and_the_keys_of_every_cut():
    span, prompt, total = range(10, 14), 30, 36
    other = pc.other_window(span, "episode")
    assert other is not None and len(other) == 4 and other.stop <= span.start
    assert other == pc.other_window(span, "episode")
    assert pc.other_window(range(2, 6), "episode") is None
    assert pc.pairs("none", span, prompt, total, other) is None
    assert pc.pairs("direct", span, prompt, total, other) == (range(30, 36), span)
    assert pc.pairs("indirect", span, prompt, total, other) == (range(14, 30), span)
    assert pc.pairs("both", span, prompt, total, other) == (range(14, 36), span)
    assert pc.pairs("last", span, prompt, total, other) == (range(35, 36), span)
    assert pc.pairs("other", span, prompt, total, other) == (range(30, 36), other)
    assert pc.pairs("other", span, prompt, total, None) is None


def test_cutting_closes_exactly_the_named_attention_and_is_undone():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5ForCausalLM"):
        pytest.skip("this transformers has no Qwen3.5")
    torch.manual_seed(0)
    config = transformers.Qwen3_5TextConfig(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
        linear_num_value_heads=4,
    )  # fmt: skip
    assert config.layer_types.count("full_attention") == 1
    model = transformers.Qwen3_5ForCausalLM(config).eval()
    model.set_attn_implementation("eager")
    ids = torch.arange(12)[None]

    def weights(cut):
        with pc.cutting(model, cut) as seen, torch.no_grad():
            out = model(input_ids=ids, output_attentions=True)
        assert seen["calls"] == 1
        (w,) = [a for a in out.attentions if a is not None]
        return w[0], out.logits[0]

    plain, plain_logits = weights(None)
    with torch.no_grad():
        assert torch.allclose(
            model(input_ids=ids).logits[0], plain_logits, atol=1e-5
        )  # the patch alone changes nothing
    q, k = range(9, 12), range(3, 5)
    cut, cut_logits = weights((q, k))
    assert float(plain[:, 9:12, 3:5].min()) > 0
    assert float(cut[:, 9:12, 3:5].abs().max()) == 0
    assert torch.allclose(cut.sum(-1), torch.ones_like(cut.sum(-1)), atol=1e-5)
    assert torch.allclose(cut[:, :9], plain[:, :9], atol=1e-6)  # other queries attend as before
    assert torch.allclose(cut_logits[:9], plain_logits[:9], atol=1e-5)
    assert not torch.allclose(cut_logits[9:], plain_logits[9:], atol=1e-5)
    with torch.no_grad():
        assert torch.allclose(model(input_ids=ids).logits[0], plain_logits, atol=1e-5)  # undone


def test_ratio_and_summarize():
    plan, records = {}, []
    for t in range(6):
        for s in range(2):
            e = f"t{t}-s{s}"
            plan[e] = {"task_id": f"t{t}", "pair_id": f"p{t // 2}"}
            base = 8.0 + t
            plain = dict.fromkeys(pc.CUTS, base)
            edited = {
                "none": base - 4,
                "direct": base - 1,
                "indirect": base - 3,
                "both": base,
                "last": base - 2,
                "other": base - 4,
            }
            records.append(
                {
                    "episode_id": e, "reason": None, "calls_after": s,
                    "plain": {"tokens": 50, "span": [10, 14], "other": [0, 4], "log_odds": plain},
                    "edited": {"tokens": 52, "span": [10, 16], "other": [0, 6], "log_odds": edited},
                }
            )  # fmt: skip
    records.append({"episode_id": "skipped", "reason": "no_difference", "calls_after": 0})
    out = pc.summarize(records, plan)
    assert out["episodes"] == 12 and out["skipped"] == 1
    assert out["cuts"]["none"]["shift"]["mean"] == pytest.approx(-4.0)
    assert out["cuts"]["direct"]["share_of_uncut"]["ratio"] == pytest.approx(0.25)
    assert out["cuts"]["indirect"]["share_of_uncut"]["ratio"] == pytest.approx(0.75)
    assert out["cuts"]["both"]["share_of_uncut"]["ci95"] == pytest.approx([0.0, 0.0])
    assert out["cuts"]["other"]["unedited_change"]["mean"] == pytest.approx(0.0)
    assert out["read_last_on_screen"]["none"]["episodes"] == 6
    assert out["tokens"] == {"span_edited": 6.0, "span_plain": 4.0, "between": 36.0}
