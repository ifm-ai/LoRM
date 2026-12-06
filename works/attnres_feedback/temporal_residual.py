"""The Temporal Residual's carry (Cai, Zhu and Arora, 2026, https://arxiv.org/abs/2611.29843, Sec. 2), trained from
scratch with latent feedback's recipe.

Every sublayer f reads a weighted sum of the residual stream A and a second stream B and writes its output to both,

    u = r_A A + r_B B,  y = f(u),  A <- A + y,  B <- B + s_B y,

with scalars r_A, r_B, s_B per sublayer starting at 1, 0, 1, so training starts from the plain Transformer. A starts
from the token embedding and the head reads A. B starts from the previous position's final B through an RMSNorm whose
gain starts at the embedding's scale, B_0(t) = g rms(B_L(t - 1)), and from zeros at the first position. Passes over
the sequence solve that recurrence: the first starts B from zeros, each later one from the earlier pass's final B,
detached; token-by-token decoding is the fixed point. It adds no matrix: three scalars per sublayer and one gain.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from lorm.model.block import Block
from lorm.model.config import InstanceConfig, ModelConfig
from lorm.model.transformer import Transformer
from lorm.registry import MODELS


@dataclass(frozen=True)
class TemporalResidualConfig(InstanceConfig):
    name: ClassVar[str] = "temporal_residual"
    # Passes of a default call; training may draw its own (lorm.train.algo.SampledPasses).
    passes: int = 2
    # Initial gain of the carry's RMSNorm: the embedding's scale.
    carry_gain: float = 0.02

    def __post_init__(self) -> None:
        if type(self.passes) is not int or self.passes < 1:
            raise ValueError("passes must be a positive integer.")
        if type(self.carry_gain) not in (int, float) or not self.carry_gain > 0:
            raise ValueError("carry_gain must be positive.")


class TemporalResidualBlock(Block):
    """A pre-norm block whose attention and MLP each read r_A A + r_B B and write y to A and s_B y to B."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        # One entry per sublayer: attention, then MLP.
        self.read_a, self.read_b = nn.Parameter(torch.ones(2)), nn.Parameter(torch.zeros(2))
        self.write_b = nn.Parameter(torch.ones(2))

    def forward(self, a: Tensor, b: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        update = self.attention(self.norm1(self.read_a[0] * a + self.read_b[0] * b), cos, sin)
        a, b = a + update, b + self.write_b[0] * update
        update = self.mlp(self.norm2(self.read_a[1] * a + self.read_b[1] * b))
        return a + update, b + self.write_b[1] * update


class TemporalResidualTransformer(Transformer):
    config_class = TemporalResidualConfig

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.backbone.blocks = nn.ModuleList(TemporalResidualBlock(config) for _ in range(config.n_layers))
        self.carry_gain = nn.Parameter(torch.full((config.dim,), float(config.instance.carry_gain)))
        # Single-pass updates leave the carry's gain without gradients.
        self.conditional_parameters = True

    def passes_of(self, passes: int | None) -> int:
        passes = self.config.instance.passes if passes is None else passes
        if type(passes) is not int or passes < 1:
            raise ValueError("passes must be a positive integer.")
        return passes

    def forward(self, input_ids: Tensor, *, passes: int | None = None) -> Tensor:
        """The logits of the last of `passes` passes, read from A; earlier passes run without gradients, and the
        carry into the last pass has them for its gain only."""
        passes = self.passes_of(passes)
        x, cos, sin = self.embed(input_ids)
        b = None
        for index in range(passes):
            with torch.set_grad_enabled(torch.is_grad_enabled() and index == passes - 1):
                a = x if torch.is_grad_enabled() else x.detach()
                b = torch.zeros_like(x) if b is None else self.carried(b.detach())
                for block in self.backbone.blocks:
                    a, b = block(a, b, cos, sin)
        return self.readout(a)

    def carried(self, b: Tensor) -> Tensor:
        """B_0 of each position: g rms(B_L) of the previous position, zeros at the first."""
        state = (self.carry_gain * F.rms_norm(b, (b.shape[-1],), eps=self.config.norm_eps)).to(b.dtype)
        return F.pad(state[:, :-1], (0, 0, 1, 0))

    @classmethod
    def eval_variants(cls, config: ModelConfig, passes: list[int] = ()) -> dict[str, dict]:
        """eval/nll@P{k}: the loss after k passes; P1 is the model without the carry."""
        return {f"P{k}": {"passes": k} for k in passes}

    def forward_macs(self, shape: tuple[int, int], *, passes: int | None = None, **options) -> int:
        # The stream mixes are not matrix products.
        stack = self.backbone.forward_macs((*shape, self.config.dim))
        return super().forward_macs(shape, **options) + (self.passes_of(passes) - 1) * stack

    def no_grad_macs(self, shape: tuple[int, int], *, passes: int | None = None, **options) -> int:
        return (self.passes_of(passes) - 1) * self.backbone.forward_macs((*shape, self.config.dim))

    def preserved_parameters(self) -> list[nn.Parameter]:
        # 1, 0, 1 and the embedding's scale, so training starts from the plain Transformer.
        return [self.carry_gain] + [p for block in self.backbone.blocks for p in (block.read_a, block.read_b,
                                                                                  block.write_b)]


MODELS["temporal_residual"] = TemporalResidualTransformer
