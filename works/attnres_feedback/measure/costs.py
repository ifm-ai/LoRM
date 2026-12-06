"""Training cost of the 778M arms on one GPU: time per update and peak memory of the forward and backward, compiled as
training compiles them (train.compile: blocks), on random tokens with bfloat16 autocast and without the optimizer or
communication. Every arm runs the same 16 sequences of 2,048 tokens per update, in two microbatches of 8.

    python -m works.attnres_feedback.measure.costs [ARM ...] [--updates 10]

Feedback arms and the Temporal Residual train with one pass on 15% of updates and two on the rest: their time is 0.15 x
one pass + 0.85 x two passes, their memory that of two passes. Runs get updates in inverse proportion to their training
FLOPs per token, so the time to the same training FLOPs, relative to the Transformer, is (time per update / FLOPs per
token) over the Transformer's. Each arm runs in its own process, so its peak memory and compiled graphs are its own.
"""

import argparse
import subprocess
import sys
import time

import torch

from lorm.model import ModelConfig, build_model, initialize
from lorm.train.algo import training_flops_per_token
from lorm.train.config import load_config
from lorm.train.loss import causal_loss
import works.attnres_feedback  # noqa: F401
from works.attnres_feedback.make_config import CORE, HERE, SIZES

ARMS = ["transformer", "feedback", "transformer-attnres", "feedback-attnres-blocks", "transformer-ihc", "feedback-ihc",
        "feedback-ihc-stream", "temporal-residual"]
MIX, LENGTH, MICROBATCHES, MICROBATCH = {1: 0.15, 2: 0.85}, 2048, 2, 8


def config_of(arm: str) -> dict:
    return load_config(HERE / "configs" / CORE.get(arm, f"{arm}.yaml"))


def sampled(arm: str) -> bool:
    """Whether the arm trains on a mix of one and two passes."""
    return config_of(arm).get("algo", {}).get("name") == "sampled_passes"


def build(arm: str):
    config = config_of(arm)
    dim, layers, heads, hidden = SIZES["778m"]
    config["model"] |= {"dim": dim, "n_layers": layers, "n_heads": heads, "n_kv_heads": heads, "hidden_dim": hidden}
    torch.manual_seed(0)
    model = build_model(ModelConfig.from_dict(config["model"]))
    initialize(model)
    return model


def measure(arm: str, passes: int, updates: int) -> None:
    """Prints the arm's FLOPs per token, ms per update and peak GiB at `passes`."""
    model = build(arm).cuda()
    model.compile_blocks()
    options = {"passes": passes} if sampled(arm) else {}
    batches = torch.randint(0, model.config.vocab_size, (MICROBATCHES, MICROBATCH, LENGTH), device="cuda",
                            generator=torch.Generator("cuda").manual_seed(1))

    def update():
        model.zero_grad(set_to_none=True)
        for tokens in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = causal_loss(model(tokens, **options), tokens)
            (loss / tokens.numel()).backward()

    for _ in range(4):  # compiles, then warms up
        update()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(updates):
        update()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - started) / updates * 1e3
    print(training_flops_per_token(model, LENGTH, **options), ms, torch.cuda.max_memory_allocated() / 2**30)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("arms", nargs="*", default=ARMS)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--measure", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        return measure(args.measure[0], int(args.measure[1]), args.updates)
    rows = {}
    for arm in dict.fromkeys(["transformer"] + args.arms):
        runs = {}
        for passes in MIX if sampled(arm) else [1]:
            out = subprocess.run([sys.executable, "-m", __spec__.name, "--measure", arm, str(passes),
                                  "--updates", str(args.updates)], check=True, capture_output=True, text=True)
            runs[passes] = [float(v) for v in out.stdout.split()[-3:]]
            print(f"{arm:24s} {passes} pass{'es' if passes > 1 else '  '}: {runs[passes][1]:6.1f} ms per update, "
                  f"{runs[passes][2]:4.1f} GiB", flush=True)
        mix = MIX if len(runs) > 1 else {1: 1.0}
        flops, ms = (sum(mix[p] * runs[p][i] for p in runs) for i in (0, 1))
        rows[arm] = flops, ms, max(run[2] for run in runs.values())
        t_flops, t_ms, t_memory = rows["transformer"]
        print(f"{arm:24s} relative to the Transformer: updates {t_flops / flops:.3f}x, time to the same FLOPs "
              f"{ms * t_flops / (flops * t_ms):.3f}x, memory {rows[arm][2] / t_memory:.3f}x", flush=True)


if __name__ == "__main__":
    main()
