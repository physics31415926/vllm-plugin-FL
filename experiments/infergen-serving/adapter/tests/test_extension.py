"""Offline CPU tests; requires torch, reviewed Transformers, and pinned InferGen on PYTHONPATH."""

import tempfile
import unittest
from pathlib import Path

import torch
from fl_infergen_minicpm5.extension import (
    TrainingForward,
    compile_plan,
    export_boundaries,
)
from safetensors.torch import save_file
from transformers import MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM


def abi(ids):
    b, t = ids.shape
    return (
        ids,
        torch.arange(t).expand_as(ids),
        torch.ones(b, 1, t, t, dtype=torch.bool).tril(),
    )


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1337)
        torch.set_num_threads(1)
        config = MiniCPM5MoeConfig(
            vocab_size=97,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=128,
            moe_intermediate_size=32,
            num_experts_per_tok=2,
            n_shared_experts=1,
            n_routed_experts=8,
            n_group=2,
            topk_group=1,
            mlp_layer_types=["dense", "sparse"],
            attn_implementation="sdpa",
            experts_implementation="eager",
        )
        self.source = TrainingForward(MiniCPM5MoeForCausalLM(config)).eval()
        self.block = self.source.model.model.layers[1].mlp

    @torch.no_grad()
    def test_real_expert_weights_and_incremental_logits(self):
        ids = torch.randint(3, 97, (2, 9))
        plan = compile_plan(self.source, abi(ids[:, :5]))
        self.assertEqual(len(plan.slots), 4)
        self.assertIs(plan.graph.certified_moe_1, self.block)
        expected = self.source(*abi(ids))
        prefill, kv = plan.step(ids[:, :3])
        tail, _ = plan.step(ids[:, 3:], kv)
        torch.testing.assert_close(
            torch.cat((prefill, tail), 1), expected, atol=1e-5, rtol=1e-5
        )

    def test_reject_hook_and_restore_after_export_failure(self):
        net = self.source.model
        with (
            self.block.experts.register_forward_hook(lambda *args: None),
            self.assertRaisesRegex(ValueError, "hook"),
            export_boundaries(net),
        ):
            self.fail("unreviewed hook accepted")
        with self.assertRaisesRegex(RuntimeError, "forced"), export_boundaries(net):
            raise RuntimeError("forced export failure")
        self.assertIs(net.model.layers[1].mlp, self.block)

    def test_refuse_noncausal_mask(self):
        ids, positions, mask = abi(torch.ones((2, 5), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "causal mask"):
            compile_plan(self.source, (ids, positions, ~mask))

    def test_original_checkpoint_layout_loads_all_weights(self):
        # MiniCPM5's published index contains individual gate/up/down tensors,
        # not the packed expert parameters exposed by Transformers at runtime.
        original = self.source.model
        state = original.state_dict()
        disk = {}
        for key, tensor in state.items():
            if key.endswith(".experts.gate_up_proj"):
                for i, expert in enumerate(tensor):
                    for name, part in zip(
                        ("gate_proj", "up_proj"), expert.chunk(2, dim=0)
                    ):
                        disk[
                            key.removesuffix("gate_up_proj") + f"{i}.{name}.weight"
                        ] = part.clone()
            elif key.endswith(".experts.down_proj"):
                for i, expert in enumerate(tensor):
                    disk[key.removesuffix("down_proj") + f"{i}.down_proj.weight"] = (
                        expert.clone()
                    )
            else:
                disk[key.replace(".q_gate_proj.", ".q_proj.")] = tensor.clone()
        with tempfile.TemporaryDirectory() as directory:
            original.config.save_pretrained(directory)
            save_file(disk, str(Path(directory) / "model.safetensors"))
            loaded, info = MiniCPM5MoeForCausalLM.from_pretrained(
                directory,
                local_files_only=True,
                use_safetensors=True,
                output_loading_info=True,
                experts_implementation="eager",
                attn_implementation="sdpa",
            )
        self.assertFalse(any(info.values()), info)
        for key, tensor in loaded.state_dict().items():
            torch.testing.assert_close(tensor, state[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
