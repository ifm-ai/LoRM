import os

import pytest
import torch

from lorm.model import ModelConfig, build_model, initialize
from lorm.train import run
import works.attnres_feedback  # noqa: F401

SETTINGS = dict(vocab_size=17, dim=16, n_layers=3, n_heads=2, n_kv_heads=1, hidden_dim=32, max_seq_len=8,
                attention_backend="sdpa")


def temporal_residual(randomize=True, **instance):
    """A random model, its stream scalars and carry gain included unless `randomize` is off."""
    torch.manual_seed(0)
    model = build_model(ModelConfig.from_dict({**SETTINGS, "instance": {"name": "temporal_residual", **instance}}))
    model = model.double()
    initialize(model, std=0.2)
    for name, p in model.named_parameters():
        if randomize and (name.endswith(("read_a", "read_b", "write_b")) or name == "carry_gain"):
            torch.nn.init.normal_(p, std=1.0)
    return model.eval()


def test_settings_are_checked():
    for bad in ({"passes": 0}, {"carry_gain": 0}, {"carry_gain": "0.02"}):
        with pytest.raises(ValueError):
            temporal_residual(**bad)


def test_it_starts_as_the_plain_transformer():
    model = temporal_residual(randomize=False)
    assert all(torch.equal(b.read_a, torch.ones(2)) and torch.equal(b.read_b, torch.zeros(2))
               and torch.equal(b.write_b, torch.ones(2)) for b in model.backbone.blocks)
    torch.manual_seed(0)
    plain = build_model(ModelConfig.from_dict(SETTINGS)).double().eval()
    plain.load_state_dict({k: v for k, v in model.state_dict().items()
                           if not k.endswith(("read_a", "read_b", "write_b")) and k != "carry_gain"})
    tokens = torch.randint(0, 17, (2, 8), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for passes in (1, 3):
            torch.testing.assert_close(model(tokens, passes=passes), plain(tokens), rtol=0, atol=0)


def test_passes_converge_to_token_by_token_decoding():
    model = temporal_residual()
    tokens = torch.randint(0, 17, (2, 8), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert (model(tokens, passes=2) - model(tokens, passes=1)).abs().max() > 1e-3
        exact = torch.cat([model(tokens[:, :t + 1], passes=t + 1)[:, -1:] for t in range(8)], 1)
        torch.testing.assert_close(model(tokens, passes=8), exact, rtol=1e-7, atol=1e-7)


def test_the_carry_is_causal():
    model = temporal_residual(passes=3)
    tokens = torch.randint(0, 17, (2, 8), generator=torch.Generator().manual_seed(1))
    changed = tokens.clone()
    changed[:, 5] = (changed[:, 5] + 1) % 17
    with torch.no_grad():
        torch.testing.assert_close(model(changed)[:, :5], model(tokens)[:, :5], rtol=0, atol=0)


def test_flops_count_each_pass_and_no_matrix():
    shape, plain = (1, 8), build_model(ModelConfig.from_dict(SETTINGS))
    model = temporal_residual()
    stack = plain.backbone.forward_macs((1, 8, 16))
    assert model.forward_macs(shape, passes=3) == plain.forward_macs(shape) + 2 * stack
    assert model.no_grad_macs(shape, passes=2) == stack
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in plain.parameters()) == 3 * 2 * 3 + 16


def test_training_runs(config):
    config["model"]["instance"] = {"name": "temporal_residual", "passes": 2}
    config["algo"] = {"name": "sampled_passes", "pass_mix": [0.5, 0.5]}
    run(config)
    assert "eval/nll" in open(os.path.join(config["output_dir"], "metrics.jsonl")).read()
