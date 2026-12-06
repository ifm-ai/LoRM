"""iHC, hyper-connections with the identity transport, with latent feedback ("Identity HC", 2026,
https://zhuanlan.zhihu.com/p/2010852389670908320).

The residual is n streams (n = 4). Each sublayer reads a weighted sum of the streams and writes its update into every
stream with its own weight, both from one projection of all RMS-normalized streams (mHC, arXiv:2512.24880):

    x_{l+1} = x_l + diag(h_post) f(sum_i h_pre_i x_{l,i}),   h_pre = sigmoid(.),  h_post = 2 sigmoid(.).

There is no residual matrix between the streams (mHC's Sinkhorn matrix is the identity here). The embedding is
copied into every stream and the head reads their mean. The routing runs in float32.

Feedback runs passes over the whole sequence, each later pass reading the previous position's mean final stream of
the earlier pass, detached, through W rms(.):
- `embedding`: added to the embedding before it is copied into the streams (the latent feedback Transformer's form);
- `stream`: held in an extra stream that no sublayer writes. The routers see it and read it with its own weight; the
  head reads the mean of the token streams only. One pass leaves the stream out, the same as zeros there.

The routing is arranged as mHC's kernels arrange it (Sec. 4.3.1) to touch the streams fewer times: the gate logits are
s W x, with s the inverse RMS of the raw streams, rather than W (s x); a missing feedback stream drops out of the sums
instead of being padded with zeros; the feedback stream gets a zero write weight rather than being re-attached.
"""

from dataclasses import dataclass
from typing import Callable, ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from lorm.model.block import Block
from lorm.model.config import InstanceConfig, ModelConfig
from lorm.model.transformer import Transformer
from lorm.registry import MODELS


@dataclass(frozen=True)
class IHCConfig(InstanceConfig):
    name: ClassVar[str] = "ihc"
    num_streams: int = 4
    # What a later pass reads of the earlier one, and where: "none" (one pass), "embedding" or "stream".
    feedback: str = "none"
    # Passes of a default call; training may draw its own (lorm.train.algo.SampledPasses).
    passes: int = 1

    def __post_init__(self) -> None:
        if type(self.num_streams) is not int or self.num_streams < 1:
            raise ValueError("num_streams must be a positive integer.")
        if self.feedback not in ("none", "embedding", "stream"):
            raise ValueError("feedback must be none, embedding or stream.")
        if type(self.passes) is not int or self.passes < 1 or (self.feedback == "none" and self.passes != 1):
            raise ValueError("passes must be a positive integer, and 1 without feedback.")


class Router(nn.Module):
    """One sublayer's read and write weights over the n token streams; with an extra feedback stream it sees n + 1
    streams, reads n + 1 and writes n."""

    def __init__(self, dim: int, streams: int, extra: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_streams, self.eps = streams, eps
        self.read_write = nn.Linear((streams + extra) * dim, 2 * streams + extra, bias=False)
        self.read_write_scale = nn.Parameter(torch.full((2,), .01))
        self.read_write_bias = nn.Parameter(torch.zeros(2 * streams + extra))

    def forward(self, streams: Tensor, branch: Callable[[Tensor], Tensor]) -> Tensor:
        n, rows = self.num_streams, streams.shape[-2]
        dtype = torch.float64 if streams.dtype == torch.float64 else torch.float32
        reads = self.read_write_bias.numel() - n
        with torch.autocast(streams.device.type, enabled=False):
            values = streams.to(dtype)
            flat = values.flatten(-2)
            # The RMS runs over every stream the router sees, a missing feedback stream counting as zeros; its weight
            # columns and read gate drop out (the gate before the sigmoid: dropped after it, the compiled one-pass
            # block saved its mid-block streams).
            inverse_rms = (flat.square().sum(-1, keepdim=True) / self.read_write.in_features + self.eps).rsqrt()
            gates = inverse_rms * F.linear(flat, self.read_write.weight[:, :flat.shape[-1]].to(dtype))
            bias = self.read_write_bias.to(dtype)
            pre = (self.read_write_scale[0].to(dtype) * gates[..., :rows] + bias[:rows]).sigmoid()
            post = 2 * (self.read_write_scale[1].to(dtype) * gates[..., reads:] + bias[reads:]).sigmoid()
            hidden = (pre.unsqueeze(-1) * values).sum(-2).to(streams.dtype)
        update = branch(hidden)
        with torch.autocast(streams.device.type, enabled=False):
            if rows > n:
                # A zero write weight keeps the feedback stream exactly (x + 0 u = x). Re-attached with torch.cat
                # instead, it made each compiled block save its mid-block streams for the backward.
                post = torch.cat((post, post.new_zeros(*post.shape[:-1], rows - n)), -1)
            return (values + post.unsqueeze(-1) * update.to(dtype).unsqueeze(-2)).to(streams.dtype)

    def forward_macs(self, tokens: int) -> int:
        return tokens * self.read_write.weight.numel()


class IHCBlock(nn.Module):
    """A pre-norm block whose attention and MLP each read and write the streams through their own router."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        spec = config.instance
        extra = int(spec.feedback == "stream")
        self.block = Block(config)
        self.attention_connection = Router(config.dim, spec.num_streams, extra)
        self.mlp_connection = Router(config.dim, spec.num_streams, extra)

    def forward(self, streams: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        block = self.block
        streams = self.attention_connection(streams, lambda x: block.attention(block.norm1(x), cos, sin))
        return self.mlp_connection(streams, lambda x: block.mlp(block.norm2(x)))

    def forward_macs(self, shape: tuple[int, int, int]) -> int:
        tokens = shape[0] * shape[1]
        return (self.block.forward_macs(shape) + self.attention_connection.forward_macs(tokens)
                + self.mlp_connection.forward_macs(tokens))

    def matrices(self) -> list[nn.Parameter]:
        # The routers stay on AdamW.
        return self.block.matrices()


class IHCTransformer(Transformer):
    config_class = IHCConfig

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.backbone.blocks = nn.ModuleList(IHCBlock(config) for _ in range(config.n_layers))
        feedback = config.instance.feedback != "none"
        self.fusion = nn.Linear(config.dim, config.dim, bias=False) if feedback else None
        # Single-pass updates leave the fusion without gradients.
        self.conditional_parameters = feedback

    def compile_blocks(self) -> None:
        # Whole, routing included: an iHC block calls its inner Block's sublayers, never its forward.
        for block in self.backbone.blocks:
            block.compile()

    def passes_of(self, passes: int | None) -> int:
        passes = self.config.instance.passes if passes is None else passes
        if type(passes) is not int or passes < 1 or (passes > 1 and self.fusion is None):
            raise ValueError("passes must be a positive integer, and 1 without feedback.")
        return passes

    def forward(self, input_ids: Tensor, *, passes: int | None = None) -> Tensor:
        """The logits of the last of `passes` passes; earlier passes run without gradients."""
        spec, passes = self.config.instance, self.passes_of(passes)
        x, cos, sin = self.embed(input_ids)
        n = spec.num_streams
        state = copies = x.unsqueeze(-2).expand(*x.shape[:-1], n, x.shape[-1])
        for index in range(passes):
            with torch.set_grad_enabled(torch.is_grad_enabled() and index == passes - 1):
                if index:
                    fed = self.fusion(F.rms_norm(top.detach(), (x.shape[-1],), eps=self.config.norm_eps))
                    # Position t reads position t - 1; the first position reads zeros.
                    term = F.pad(fed[:, :-1], (0, 0, 1, 0))
                    state = (torch.cat((copies, term.unsqueeze(-2)), -2) if spec.feedback == "stream"
                             else (x + term).unsqueeze(-2).expand_as(copies))
                top = self.blocks(state, cos, sin)[..., :n, :].mean(-2)
        return self.readout(top)

    @classmethod
    def eval_variants(cls, config: ModelConfig, passes: list[int] = ()) -> dict[str, dict]:
        """eval/nll@P{k}: the loss after k passes; P1 is the model without feedback."""
        return {f"P{k}": {"passes": k} for k in passes}

    def fusion_macs(self, shape: tuple[int, int]) -> int:
        return 0 if self.fusion is None else shape[0] * shape[1] * self.fusion.weight.numel()

    def forward_macs(self, shape: tuple[int, int], *, passes: int | None = None, **options) -> int:
        earlier = self.passes_of(passes) - 1
        stack = self.backbone.forward_macs((*shape, self.config.dim))
        return super().forward_macs(shape, **options) + earlier * (stack + self.fusion_macs(shape))

    def no_grad_macs(self, shape: tuple[int, int], *, passes: int | None = None, **options) -> int:
        """Earlier passes run without gradients; the fusion feeding the last pass computes only its weight's
        gradient, half a backward."""
        earlier = self.passes_of(passes) - 1
        if not earlier:
            return 0
        fusion = self.fusion_macs(shape)
        return earlier * self.backbone.forward_macs((*shape, self.config.dim)) + (earlier - 1) * fusion + fusion // 2

    def hidden_matrices(self) -> list[nn.Parameter]:
        return super().hidden_matrices() + ([] if self.fusion is None else [self.fusion.weight])

    def preserved_parameters(self) -> list[nn.Parameter]:
        # Scales of 0.01 and zero biases start every read weight near 1/2 and every write weight near 1.
        return [p for m in self.modules() if isinstance(m, Router) for p in (m.read_write_scale, m.read_write_bias)]


MODELS["ihc"] = IHCTransformer
