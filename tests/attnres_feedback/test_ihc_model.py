import os

import pytest
import torch

from lorm.model import ModelConfig, build_model, initialize
from lorm.train import run
import works.attnres_feedback.ihc  # noqa: F401

SETTINGS = dict(vocab_size=17, dim=16, n_layers=3, n_heads=2, n_kv_heads=1, hidden_dim=32, max_seq_len=8,
                attention_backend="sdpa")


def ihc(**instance):
    """A random model, routing scales and biases included."""
    torch.manual_seed(0)
    model = build_model(ModelConfig.from_dict({**SETTINGS, "instance": {"name": "ihc", **instance}})).double()
    initialize(model, std=0.2)
    for name, p in model.named_parameters():
        if "read_write_" in name:
            torch.nn.init.normal_(p, std=1.0)
    return model.eval()


def test_settings_are_checked():
    for bad in ({"feedback": "top"}, {"passes": 2}, {"num_streams": 0}, {"feedback": "stream", "passes": 0}):
        with pytest.raises(ValueError):
            ihc(**bad)


def test_routers_start_reading_half_and_writing_once():
    model = build_model(ModelConfig.from_dict({**SETTINGS, "instance": {"name": "ihc"}}))
    initialize(model)
    router = model.backbone.blocks[0].attention_connection
    assert router.read_write_bias.abs().sum() == 0 and torch.equal(router.read_write_scale, torch.full((2,), .01))
    streams, seen = torch.randn(2, 5, 4, 16), []
    out = router(streams, lambda x: seen.append(x) or x)
    torch.testing.assert_close(seen[0], streams.sum(-2) / 2, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out, streams + seen[0].unsqueeze(-2), rtol=1e-2, atol=1e-2)


def test_the_feedback_stream_is_never_written_and_a_missing_one_counts_as_zeros():
    router = ihc(feedback="stream", passes=2).backbone.blocks[0].attention_connection
    streams = torch.randn(2, 5, 4, 16, dtype=torch.float64)
    padded = torch.cat((streams, torch.zeros_like(streams[..., :1, :])), -2)
    out = router(padded, torch.sin)
    torch.testing.assert_close(router(streams, torch.sin), out[..., :4, :], rtol=1e-12, atol=1e-12)
    fed = padded.clone()
    fed[..., 4, :] = torch.randn(2, 5, 16, dtype=torch.float64)
    assert torch.equal(router(fed, torch.sin)[..., 4, :], fed[..., 4, :])


def test_one_embedding_pass_is_the_plain_model():
    model, plain = ihc(feedback="embedding", passes=2), ihc()
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("fusion.")})
    tokens = torch.randint(0, 17, (2, 8), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(model(tokens, passes=1), plain(tokens), rtol=0, atol=0)
        assert (model(tokens) - plain(tokens)).abs().max() > 1e-3


@pytest.mark.parametrize("feedback", ["embedding", "stream"])
def test_passes_converge_to_token_by_token_decoding(feedback):
    model = ihc(feedback=feedback, passes=2)
    tokens = torch.randint(0, 17, (2, 8), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        exact = torch.cat([model(tokens[:, :t + 1], passes=t + 1)[:, -1:] for t in range(8)], 1)
        torch.testing.assert_close(model(tokens, passes=8), exact, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("feedback", ["embedding", "stream"])
def test_feedback_is_causal(feedback):
    model = ihc(feedback=feedback, passes=3)
    tokens = torch.randint(0, 17, (2, 8), generator=torch.Generator().manual_seed(1))
    changed = tokens.clone()
    changed[:, 5] = (changed[:, 5] + 1) % 17
    with torch.no_grad():
        torch.testing.assert_close(model(changed)[:, :5], model(tokens)[:, :5], rtol=0, atol=0)


def test_flops_count_routers_each_pass_and_the_fusion():
    shape, plain = (1, 8), ihc()
    block = plain.backbone.blocks[0]
    assert block.forward_macs((1, 8, 16)) == block.block.forward_macs((1, 8, 16)) + 2 * 8 * 8 * 64
    stack = plain.backbone.forward_macs((1, 8, 16))
    model = ihc(feedback="embedding", passes=2)
    assert model.forward_macs(shape, passes=3) == plain.forward_macs(shape) + 2 * (stack + 8 * 256)
    assert model.no_grad_macs(shape, passes=2) == stack + 8 * 256 // 2


@pytest.mark.parametrize("instance, algo", [({}, "standard"),
                                            ({"feedback": "embedding", "passes": 2}, "sampled_passes"),
                                            ({"feedback": "stream", "passes": 2}, "sampled_passes")])
def test_training_runs(config, instance, algo):
    config["model"]["n_layers"] = 2
    config["model"]["instance"] = {"name": "ihc", **instance}
    config["algo"] = {"name": algo, "pass_mix": [0.5, 0.5]} if algo == "sampled_passes" else {"name": algo}
    run(config)
    assert "eval/nll" in open(os.path.join(config["output_dir"], "metrics.jsonl")).read()
