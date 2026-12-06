# Attention Residuals with Latent Feedback

Block Attention Residuals ([Kimi Team, 2026](https://arxiv.org/abs/2603.15031)) replace the residual sum with a softmax
over depth: every sublayer reads its own mix of the embedding, the finished blocks and its block's running sum. This
folder adds latent feedback to that model, at 134M and 778M parameters, and compares how to feed back. At 778M it also
adds feedback to iHC, hyper-connections with the identity transport
([Identity HC, 2026](https://zhuanlan.zhihu.com/p/2010852389670908320)). It also trains the Temporal Residual
([Cai et al., 2026](https://arxiv.org/abs/2611.29843)), a second stream carried across positions, on the same recipe.

[Interactive map](https://huskydoge.github.io/attnres-feedback-map/) of the model. Back to the [repository README](../../README.md).

| File | Contents |
| --- | --- |
| `model.py` | AttnRes Transformer with optional feedback (`instance.name: attnres`) |
| `ihc.py` | iHC Transformer with optional feedback (`instance.name: ihc`) |
| `temporal_residual.py` | The Temporal Residual (`instance.name: temporal_residual`) |
| `configs/*.yaml` | One config per arm |
| `configs/runs.csv` | Every run: arm, U/N, seed, learning rate, weight decay, schedule, validation loss |
| `make_config.py`, `train.py` | A run's config from `runs.csv`; training entry point |
| `measure/patterns.py`, `figures.py` | Each depth mix's softmax weights; their heatmaps |
| `measure/costs.py` | Training time and peak memory of each 778M arm on one GPU |
| `results/` | Task BPB of the seeded 134M runs and the 778M runs; the depth patterns |

## Arms

| Config | Model |
| --- | --- |
| `transformer-attnres` | AttnRes, 2-layer blocks, depth logits scaled by dim^-1/2 |
| `feedback-attnres-top` | + the previous position's output mix, through W, added to the embedding |
| `feedback-attnres-blocks` | + the previous position's six blocks, each through W, as extra sources of every mix |
| `feedback-attnres-blocks-identity` | the same blocks fed back unchanged (no RMSNorm, no W) |
| `feedback-attnres-blocks-shift0` | the same blocks from the position's own earlier pass |
| `loop2-attnres` | a 2x loop: the second visit reads the first visit's blocks; both visits train |
| `transformer-ihc` | iHC, 4 streams; each sublayer reads a weighted sum of them and writes to each with its own weight |
| `feedback-ihc` | + the previous position's mean final stream, through W, added to the embedding before the copy |
| `feedback-ihc-stream` | the same term in a fifth stream that the routers see and no sublayer writes |
| `temporal-residual` | a second stream that every sublayer reads and writes, carried from the previous position |

Feedback arms and the Temporal Residual train with one pass on 15% of updates and two on the rest, and are scored at
4 passes (token-by-token decoding). `-unscaled` rows in `runs.csv` drop the logit scale.

## Training

Data and setup are the [latent feedback work](../latent_feedback/README.md)'s (D3, 0.5M tokens per update; 8 GPUs at
134M, 16 at 778M):

```bash
uv run python -m works.attnres_feedback.make_config feedback-attnres-blocks-134m-u100-lr0.177-wd0.0759-s0
torchrun --nproc-per-node 8 -m works.attnres_feedback.train \
    --config works/attnres_feedback/configs/runs/feedback-attnres-blocks-134m-u100-lr0.177-wd0.0759-s0.yaml
```

Every run spends the training FLOPs of one Transformer epoch over its U unique tokens, so arms that cost more per
token see fewer tokens.

## Results

Validation loss and task bits per byte (math, code, QA; Olmo 3 Base Easy) at each arm's tuned learning rate and weight
decay. 778M, U/N 100, one seed:

| Model | Loss ↓ | BPB ↓ |
| --- | --- | --- |
| Transformer | 2.0444 | 0.7046 |
| Latent feedback | 2.0400 | 0.7028 |
| Transformer + AttnRes | 2.0148 | 0.6865 |
| Latent feedback + AttnRes, blocks | 2.0092 | 0.6799 |
| Transformer + iHC | 2.0144 | 0.6811 |
| Latent feedback + iHC | 2.0392 | 0.6972 |
| Latent feedback + iHC, own stream | 2.0143 | 0.6822 |
| Temporal Residual | 2.0259 | 0.6914 |

134M, mean of 3 seeds:

| Model | Loss, U/N 100 ↓ | BPB, U/N 100 ↓ | Loss, U/N 400 ↓ | BPB, U/N 400 ↓ |
| --- | --- | --- | --- | --- |
| Transformer | 2.4690 | 0.9778 | 2.3879 | 0.9236 |
| Transformer + AttnRes | 2.4354 | 0.9511 | 2.3556 | 0.9020 |
| Latent feedback | 2.4679 | 0.9733 | 2.3748 | 0.9121 |
| Latent feedback + AttnRes, top | 2.4443 | 0.9572 | | |
| Latent feedback + AttnRes, blocks | 2.4319 | 0.9473 | 2.3390 | 0.8850 |
| Loop × 2 + AttnRes | 2.4510 | 0.9597 | | |
| Temporal Residual | | | 2.3618 | 0.9052 |

At 134M, U/N 100, one seed: `-shift0` ties `blocks` (2.4324 vs 2.4320 at `lr0.177-wd0.0759-s0`), and `-identity` is
far worse (best 2.80 at two passes, above 8 at four).

## Training cost

Time to the same training FLOPs and peak memory, relative to the Transformer, at 778M on one GPU: forward and backward
of 16 sequences of 2,048 tokens per update, compiled, with bfloat16 autocast. Feedback arms and the Temporal Residual
take 0.15 x the time of one pass + 0.85 x that of two, and the memory of two.

| Model | Time ↓ | Memory ↓ |
| --- | --- | --- |
| Transformer | 1 | 1 |
| Latent feedback | 0.99 | 1.00 |
| Transformer + AttnRes | 1.14 | 1.13 |
| Latent feedback + AttnRes, blocks | 1.35 | 1.18 |
| Transformer + iHC | 1.34 | 1.27 |
| Latent feedback + iHC | 1.34 | 1.27 |
| Latent feedback + iHC, own stream | 1.37 | 1.40 |
| Temporal Residual | 1.03 | 1.09 |

```bash
python -m works.attnres_feedback.measure.costs
```

AttnRes computes its mixes in the paper's two phases, and iHC routes as DeepSeek's mHC kernels do; both give the same
function as the direct form, up to float rounding (`model.py`, `ihc.py`).

## Depth patterns

```bash
python -m works.attnres_feedback.measure.patterns runs/<run> --val data/d3/<validation shard>
python -m works.attnres_feedback.figures
```

With feedback or a loop, the second pass reads layers 5–10 of the first pass, not its top, and only in its own first
8 layers; the output mix reads the last pass.
