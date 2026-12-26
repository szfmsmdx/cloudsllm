import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools import inspect_model


def fixture():
    # Two layers, two routed experts, one shard per component. No weight files.
    dimensions = dict(hidden_size=16, vocab_size=32, num_attention_heads=2,
                      kv_lora_rank=4, q_lora_rank=8, max_position_embeddings=64,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0)
    text = dict(dimensions, num_hidden_layers=2, first_k_dense_replace=1,
                num_experts=2, num_experts_per_token=1, num_shared_experts=2,
                linear_attn_config=dict(kda_layers=[1], full_attn_layers=[2]),
                dsa_config=dict(dsa_layers=[2], index_topk=8),
                quantization_config=dict(format="mxfp4-pack-quantized", config_groups={
                    "group_0": {"weights": dict(group_size=32, num_bits=4)}}))
    draft = dict(dimensions, base_model="moonshotai/Kimi-K3.1-Pro", num_target_layers=2,
                 block_size=5, dflash_config=dict(block_size=5, target_layer_ids=[1]))
    weights = {}

    def add(shard, prefix, names):
        for name in names.split():
            weights[prefix + name] = f"model-{shard:05}-of-000005.safetensors"

    for i in (0, 1):
        add(i + 1, f"language_model.model.layers.{i}.",
            "input_layernorm.weight post_attention_layernorm.weight self_attention_res_norm.weight "
            "self_attention_res_proj.weight mlp_res_norm.weight mlp_res_proj.weight "
            "self_attn.g_proj.weight self_attn.o_proj.weight")
    add(1, "language_model.model.layers.0.self_attn.",
        "A_log dt_bias b_proj.weight f_a_proj.weight f_b_proj.weight o_norm.weight "
        "q_proj.weight k_proj.weight v_proj.weight q_conv1d.weight k_conv1d.weight v_conv1d.weight")
    add(1, "language_model.model.layers.0.mlp.", "gate_proj.weight up_proj.weight down_proj.weight")
    add(2, "language_model.model.layers.1.self_attn.",
        "q_a_proj.weight q_b_proj.weight kv_a_proj_with_mqa.weight kv_b_proj.weight "
        "q_a_layernorm.weight kv_a_layernorm.weight indexer.wq_b.weight indexer.wk.weight "
        "indexer.k_norm.weight indexer.k_norm.bias indexer.weights_proj.weight")
    moe = "language_model.model.layers.1.block_sparse_moe."
    add(2, moe, "gate.weight gate.e_score_correction_bias routed_expert_norm.weight "
        "routed_expert_up_proj.weight routed_expert_down_proj.weight shared_experts.up_proj.weight "
        "shared_experts.gate_proj.weight shared_experts.down_proj.weight")
    for expert in range(2):
        for projection in ("w1", "w2", "w3"):
            add(2, f"{moe}experts.{expert}.{projection}.", "weight_scale weight_packed")
    add(3, "language_model.", "model.embed_tokens.weight model.norm.weight lm_head.weight "
        "model.output_attn_res_norm.weight model.output_attn_res_proj.weight")
    add(4, "mm_projector.", "proj.0.weight proj.2.weight post_norm.weight")
    add(5, "vision_tower.", "patch_embed.proj.weight")
    return {"model_type": "kimi_k31", "text_config": text}, {"weight_map": weights}, draft


class TestInspectModel(unittest.TestCase):
    def setUp(self):
        self.model, self.index, self.draft = fixture()

    def inspect(self, layer=None):
        return inspect_model.inspect_layout(self.model, self.index, self.draft, layer)

    def test_shards_and_zero_based_layer_selection(self):
        self.assertEqual(self.inspect(0)["layer"]["attention"], "KDA")
        report = self.inspect(1)
        self.assertEqual(report["layer"]["attention"], "DSA")
        self.assertEqual(report["layer"]["shard"], "model-00002-of-000005.safetensors")
        self.assertEqual(report["routed_expert_tensors"], 12)
        self.assertIn("self_attn.indexer.wk.weight", report["layer"]["tensor_suffixes"])
        self.assertNotIn("layer", self.inspect())
        for invalid in (-1, 2):
            with self.assertRaisesRegex(ValueError, "layer"):
                self.inspect(invalid)

    def test_checks_every_layer_even_with_layer_filter(self):
        for name in ("0.self_attn.A_log", "1.self_attn.indexer.k_norm.bias",
                     "1.block_sparse_moe.experts.1.w3.weight_scale"):
            key = "language_model.model.layers." + name
            actual = self.index["weight_map"].pop(key)
            with self.assertRaisesRegex(ValueError, name):
                self.inspect(0)
            self.index["weight_map"][key] = actual

    def test_misplaced_tensor(self):
        self.index["weight_map"]["language_model.lm_head.weight"] = "model-00001-of-000005.safetensors"
        with self.assertRaisesRegex(ValueError, "lm_head"):
            self.inspect()

    def test_mismatched_configs(self):
        self.draft["hidden_size"] += 1
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            self.inspect()
        self.draft["hidden_size"] -= 1
        self.model["text_config"]["linear_attn_config"]["kda_layers"] = [0]
        with self.assertRaisesRegex(ValueError, "layer"):
            self.inspect()

    def test_draft_taps_must_be_unique_zero_based_dsa_indices(self):
        for invalid in ([1, 1], [0], [2], []):
            self.draft["dflash_config"]["target_layer_ids"] = invalid
            with self.assertRaisesRegex(ValueError, "DFlash2 feature"):
                self.inspect()

    def test_wrong_quantization(self):
        self.model["text_config"]["quantization_config"]["format"] = "fp8"
        with self.assertRaisesRegex(ValueError, "MXFP4"):
            self.inspect()

    def test_metadata_hash_is_checked_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            data = json.dumps(self.model).encode()
            path.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            self.assertEqual(inspect_model.read_checked(path, digest), self.model)
            path.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                inspect_model.read_checked(path, digest)


if __name__ == "__main__":
    unittest.main()
