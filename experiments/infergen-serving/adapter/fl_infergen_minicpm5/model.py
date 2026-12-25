"""Worker-importable generated model, not a native-vLLM or HF fallback."""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import infergen
import torch
from infergen import backend
from transformers import MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM

from . import ARCHITECTURE
from .extension import TrainingForward, compile_plan, hf


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _checked_config(vllm_config):
    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    for library, expected in {
        "vllm": "0.35.0",
        "torch": "2.14.0",
        "transformers": "5.25.1",
    }.items():
        _require(
            version(library).split("+")[0] == expected,
            f"requires {library}=={expected}",
        )
    # Pin the actual compiler and paged backend entry points, not an upstream
    # package version (the reviewed InferGen checkout has no wheel metadata).
    for module, expected in [
        (infergen, "0472a23a35f16879950d51ae82aaaacf9eaf5f4c4784ffd8fca441fb48a6523e"),
        (backend, "e00facf5149f2c8f42bc30da51f43b4d4680dcdf91d378d38b25f6de4b693e7b"),
    ]:
        source = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        _require(
            hashlib.sha256(source).hexdigest() == expected,
            "use InferGen revision 0b5f4edb284b2190dfa48a65768ed8412591687e",
        )
    _require(
        model.dtype == torch.bfloat16 and model.enforce_eager,
        "requires BF16 and --enforce-eager",
    )
    _require(
        all(
            getattr(parallel, field) == 1
            for field in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "decode_context_parallel_size",
            )
        ),
        "only single-device TP=PP=DP=DCP=1 is supported",
    )
    _require(
        not model.quantization
        and not model.trust_remote_code
        and not vllm_config.lora_config,
        "quantization, remote code and LoRA are not supported",
    )
    _require(
        torch.cuda.is_available()
        and torch.version.cuda is not None
        and torch.cuda.device_count() == 1,
        "expose exactly one NVIDIA H20 GPU to this worker",
    )
    _require(
        "H20" in torch.cuda.get_device_name().upper(),
        "only the reviewed H20 profile is supported",
    )
    _require(
        os.getenv("FUSIONS") == "0" and os.getenv("USE_HUB_KERNELS") == "NO",
        "requires FUSIONS=0 and USE_HUB_KERNELS=NO",
    )
    _require(
        model.hf_config.architectures == [ARCHITECTURE],
        "set the generated architecture via hf_overrides",
    )

    path = Path(model.model)
    for name, expected in [
        ("config.json", "3dce7979f4af27b9243a1fcafbc9551f1a59545b"),
        ("model.safetensors.index.json", "aa42cd1fca97d18797082f8c2a926a0afa5aaf9a"),
    ]:
        data = (path / name).read_bytes()
        _require(
            hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == expected,
            f"not the pinned openbmb/MiniCPM5-15B-A2.5B snapshot: {name}",
        )
    # File digests for the six shards and tokenizer are verified by the launcher.
    raw = json.loads((path / "config.json").read_bytes())
    config = MiniCPM5MoeConfig.from_pretrained(path, local_files_only=True)
    fields = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "n_routed_experts",
        "n_shared_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "max_position_embeddings",
        "routed_scaling_factor",
        "rms_norm_eps",
        "use_gated_attention",
    )
    for key in fields:
        _require(
            getattr(config, key) == raw[key] == getattr(model.hf_config, key),
            f"engine/HF mismatch: {key}",
        )
    return path, config


class FLInferGenMiniCPM5ForCausalLM(backend.Generated):
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, *, vllm_config, prefix=""):
        # Do not call Generated.__init__: it loads a second model and invokes
        # the stock compiler which cannot export this MoE.
        torch.nn.Module.__init__(self)
        path, config = _checked_config(vllm_config)
        net, loading = MiniCPM5MoeForCausalLM.from_pretrained(
            path,
            config=config,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            experts_implementation="eager",
            use_safetensors=True,
            local_files_only=True,
            output_loading_info=True,
        )
        # Transformers returns diagnostics *after* applying tied-weight and
        # model-specific key exceptions. Do not mistake future informational
        # fields for newly initialized/missing checkpoint parameters.
        diagnostics = {
            key: loading[key]
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
            if loading[key]
        }
        if diagnostics:
            raise ValueError(f"incomplete HF checkpoint load: {diagnostics}")
        net.eval()
        self.embedding = net.get_input_embeddings()
        experts = {
            i: layer.mlp
            for i, layer in enumerate(net.model.layers)
            if type(layer.mlp) is hf.MiniCPM5MoeMoE
        }
        ids = torch.arange(17, device="cuda").repeat(2, 1)
        mask = torch.ones(2, 1, 17, 17, device=ids.device, dtype=torch.bool).tril()
        plan = compile_plan(TrainingForward(net), (ids, ids.clone(), mask))
        layers = config.num_hidden_layers
        _require(
            len(plan.slots) == 2 * layers
            and all(slot[0] == "history" for slot in plan.slots),
            "expected one K and one V history per layer",
        )
        graph, weight = backend.paged(plan, vllm_config)
        called = [
            graph.get_submodule(n.target)
            for n in graph.graph.nodes
            if n.op == "call_module"
        ]
        paged = [m for m in called if type(m) is backend.Paged]
        _require(
            len(set(paged)) == len(paged) == layers, "attention mapping count mismatch"
        )
        for i, block in experts.items():
            _require(
                graph.get_submodule(f"certified_moe_{i}") is block
                and called.count(block) == 1,
                f"paged graph lost original routed/shared expert weights at layer {i}",
            )
        _require(
            weight.data_ptr() == net.get_output_embeddings().weight.data_ptr(),
            "LM head binding mismatch",
        )
        self.model = backend.Execute(vllm_config=vllm_config, graph=graph)
        vocab, width = weight.shape
        _require(
            (vocab, width) == (config.vocab_size, config.hidden_size),
            "unexpected LM head shape",
        )
        self.lm_head = backend.ParallelLMHead(vocab, width)
        self.lm_head.weight[:vocab].copy_(weight)
        self.logits_processor = backend.LogitsProcessor(vocab)
        backends = sorted({m.op.get_attn_backend().get_name() for m in paged})
        self._load_receipt = dict(
            actual_class=f"{type(self).__module__}.{type(self).__qualname__}",
            attention_backend=",".join(backends),
            attention_mappings=len(paged),
            kv_slots=len(plan.slots),
            expert_boundaries=len(experts),
            pid=os.getpid(),
        )

    def load_weights(self, weights):
        # DefaultModelLoader hands us a lazy checkpoint iterator. HF has already
        # materialized the exact graph above. Do not consume it or load again.
        if self._load_receipt is None:
            raise RuntimeError("weight reload is unsupported; restart the worker")
        names = set(dict(self.named_parameters()))
        if not names or any(param.is_meta for param in self.parameters()):
            raise RuntimeError("unmaterialized generated model")
        print(
            "FL_INFERGEN_READY",
            json.dumps(self._load_receipt, sort_keys=True),
            flush=True,
        )
        self._load_receipt = None
        return names
