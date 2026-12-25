"""Guard the one token-local boundary not understood by the pinned state pass.

The temporary clone exists only for FX shape analysis. The runnable plan calls
the *original* HF modules (including router bias, shared experts, and weights).
"""

import hashlib
from contextlib import contextmanager
from pathlib import Path

import infergen
import torch
from transformers.activations import SiLUActivation
from transformers.models.minicpm5_moe import modeling_minicpm5_moe as hf


class TrainingForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, positions, causal_mask):
        return self.model(
            input_ids=ids,
            position_ids=positions,
            attention_mask=causal_mask,
            use_cache=False,
        ).logits


@torch.library.custom_op("fl_infergen_minicpm5::token_experts", mutates_args=())
def _marker(hidden: torch.Tensor, layer: int) -> torch.Tensor:
    raise RuntimeError("unresolved MiniCPM5 export marker; refusing to execute")


@_marker.register_fake
def _marker_shape(hidden, layer):
    return torch.empty_like(hidden)


class _ExportOnly(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        return _marker(x, self.index)


def certify(module):
    if (
        type(module) is not hf.MiniCPM5MoeMoE
        or module.config._experts_implementation != "eager"
    ):
        raise ValueError("only the reviewed built-in MiniCPM5 eager MoE is token-local")
    allowed = {
        hf.MiniCPM5MoeMoE,
        hf.MiniCPM5MoeExperts,
        hf.MiniCPM5MoeTopkRouter,
        hf.MiniCPM5MoeMLP,
        torch.nn.Linear,
        SiLUActivation,
    }
    for child in module.modules():
        if (
            type(child) not in allowed
            or child.training
            or child._forward_hooks
            or child._forward_pre_hooks
            or "forward" in vars(child)
        ):
            raise ValueError(f"unreviewed expert implementation/hook: {type(child)}")


@contextmanager
def export_boundaries(net):
    digest = hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest()
    if digest != "bbab3b801c71c3a72d5178e673245c4700b28e9d3424a82abfe3a905e45170a7":
        raise ValueError("unreviewed MiniCPM5 modeling source")
    original = {}
    try:
        for index, layer in enumerate(net.model.layers):
            if type(layer.mlp) is hf.MiniCPM5MoeMLP:
                continue
            certify(layer.mlp)
            original[index] = layer.mlp
            layer.mlp = _ExportOnly(index)
        if not original:
            raise ValueError("expected sparse layers")
        yield original
    finally:
        for index, block in original.items():
            net.model.layers[index].mlp = block


def compile_plan(source, inputs, *, last=False):
    ids, positions, mask = inputs
    if (
        ids.ndim != 2
        or ids.dtype != torch.long
        or positions.dtype != torch.long
        or not torch.equal(
            positions, torch.arange(ids.size(1), device=ids.device).expand_as(ids)
        )
        or mask.dtype != torch.bool
        or mask.shape != (ids.size(0), 1, ids.size(1), ids.size(1))
        or not torch.equal(mask, torch.ones_like(mask).tril())
    ):
        raise ValueError(
            "expected token IDs, absolute positions and a dense causal mask"
        )

    with export_boundaries(source.model) as blocks:
        exported = infergen.export(source, inputs)

    aten = torch.ops.aten
    shapes = lambda n: tuple(map(str, infergen.shape(n)))
    batch_time = shapes(next(n for n in exported.graph.nodes if n.op == "placeholder"))
    pending = {}
    for node in exported.graph.nodes:
        if node.target == torch.ops.fl_infergen_minicpm5.token_experts.default:
            hidden, index = node.args
            if (
                type(index) is not int
                or index not in blocks
                or index in pending.values()
                or len(shapes(hidden)) != 3
                or shapes(hidden) != shapes(node)
                or shapes(hidden)[:2] != batch_time
            ):
                raise ValueError(
                    "expert boundary changed shape, batch/token axes, or layer identity"
                )
            pending[node.name] = index
            node.target, node.args = aten.clone.default, (hidden,)
        elif node.target == aten.chunk.default:
            hidden, parts, dim = node.args
            width = infergen.shape(hidden)[dim]
            if (
                type(width) is not int
                or type(parts) is not int
                or parts <= 0
                or width < parts
                or width % parts
            ):
                raise ValueError("only an exact static chunk can be normalized")
            node.target, node.args = (
                aten.split_with_sizes.default,
                (hidden, [width // parts] * parts, dim),
            )
    if set(pending.values()) != set(blocks):
        raise ValueError("missing exported sparse layers")

    plan = infergen.lower(exported, last)
    for node in plan.graph.graph.nodes:
        if node.name in pending:
            if node.target != aten.clone.default:
                raise ValueError("expert marker changed during state lowering")
            index = pending.pop(node.name)
            name = f"certified_moe_{index}"
            plan.graph.add_submodule(name, blocks[index])
            node.op, node.target = "call_module", name
    if pending:
        raise ValueError("expert markers lost during lowering")
    plan.graph.graph.lint()
    plan.graph.recompile()
    return plan
