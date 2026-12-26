"""Check Kimi K3.1 Pro and DFlash2 metadata without opening weight shards."""

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks" / "snapshots.sha256"
COMMON = ("input_layernorm post_attention_layernorm self_attention_res_norm "
          "self_attention_res_proj mlp_res_norm mlp_res_proj")
ATTENTION = {
    "KDA": "q_proj k_proj v_proj q_conv1d k_conv1d v_conv1d b_proj f_a_proj f_b_proj o_norm",
    "DSA": "q_a_proj q_b_proj q_a_layernorm kv_a_proj_with_mqa kv_b_proj kv_a_layernorm "
           "indexer.wq_b indexer.wk indexer.k_norm indexer.weights_proj",
}
PROJECTIONS = "gate_proj up_proj down_proj"


def read_checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch for {path.name}")
    return json.loads(data)


def weights(prefix, modules):
    return [f"{prefix}{name}.weight" for name in modules.split()]


def layer_tensors(attention, experts):
    yield from weights("", COMMON)
    yield from weights("self_attn.", ATTENTION[attention] + " g_proj o_proj")
    if attention == "KDA":
        yield "self_attn.A_log"
        yield "self_attn.dt_bias"
    else:
        yield "self_attn.indexer.k_norm.bias"
    if not experts:
        yield from weights("mlp.", PROJECTIONS)
        return
    moe = "block_sparse_moe."
    yield from weights(moe, "gate routed_expert_norm routed_expert_up_proj routed_expert_down_proj")
    yield moe + "gate.e_score_correction_bias"
    yield from weights(moe + "shared_experts.", PROJECTIONS)
    for expert in range(experts):
        for proj in ("w1", "w2", "w3"):
            for part in ("weight_packed", "weight_scale"):
                yield f"{moe}experts.{expert}.{proj}.{part}"


def inspect_layout(model, index, draft, layer=None):
    text = model["text_config"]
    count = text["num_hidden_layers"]
    dense = text["first_k_dense_replace"]
    experts = text["num_experts"]
    if model["model_type"] != "kimi_k31" or draft["base_model"] != "moonshotai/Kimi-K3.1-Pro":
        raise ValueError("Expected Kimi K3.1 Pro with its DFlash2 draft")
    if layer is not None and not 0 <= layer < count:
        raise ValueError(f"Expected a zero-based layer in [0, {count})")
    if not 0 <= dense < count or not 0 < text["num_experts_per_token"] <= experts:
        raise ValueError("Invalid dense layer or expert counts")
    quant = text["quantization_config"]
    group = quant["config_groups"]["group_0"]["weights"]
    if (quant["format"], group["num_bits"], group["group_size"]) != ("mxfp4-pack-quantized", 4, 32):
        raise ValueError("Expected MXFP4 routed experts with group size 32")
    for key in ("hidden_size", "vocab_size", "num_attention_heads", "q_lora_rank", "kv_lora_rank",
                "max_position_embeddings", "bos_token_id", "eos_token_id", "pad_token_id"):
        if text[key] != draft[key]:
            raise ValueError(f"Draft and target disagree on {key}")

    # The target config numbers layers from one. The checkpoint and draft start at zero.
    linear = text["linear_attn_config"]
    kda = linear["kda_layers"]
    dsa = text["dsa_config"]["dsa_layers"]
    if sorted(kda + dsa) != list(range(1, count + 1)) or linear["full_attn_layers"] != dsa:
        raise ValueError("KDA and DSA must partition all one-based layers")
    taps = draft["dflash_config"]["target_layer_ids"]
    if (draft["num_target_layers"] != count or not taps or len(set(taps)) != len(taps)
            or any(i + 1 not in dsa for i in taps)):
        raise ValueError("Expected zero-based DFlash2 feature layers on DSA blocks")
    if draft["block_size"] != draft["dflash_config"]["block_size"]:
        raise ValueError("Inconsistent DFlash2 block size")

    mapping = index["weight_map"]
    # This release puts the decoder blocks first, then three separate component shards.
    def shard(number):
        return f"model-{number:05}-of-{count + 3:06}.safetensors"

    def check(key, expected):
        if mapping.get(key) != expected:
            raise ValueError(f"Missing or misplaced tensor {key} in {expected}")

    report = {
        "scope": "Configs and index only. Weight contents and tensor shapes are unchecked.",
        "tensors": len(mapping), "shards": count + 3,
        "hidden_size": text["hidden_size"], "layers": count, "dense_layers": dense,
        "kda_layers": len(kda), "dsa_layers": len(dsa), "dsa_topk": text["dsa_config"]["index_topk"],
        "routed_experts_per_layer": experts, "experts_per_token": text["num_experts_per_token"],
        "shared_experts_per_layer": text["num_shared_experts"], "weight_format": quant["format"],
        "routed_expert_tensors": (count - dense) * experts * 6,
        "draft_target_layers_zero_based": taps, "draft_block_size": draft["block_size"],
        "decoder_shard_range_inclusive": [shard(1), shard(count)],
        "embedding_and_head": shard(count + 1), "mm_projector": shard(count + 2),
        "vision_tower": shard(count + 3),
    }
    checked = 0
    for i in range(count):
        kind = "KDA" if i + 1 in kda else "DSA"
        prefix = f"language_model.model.layers.{i}."
        expected = shard(i + 1)
        suffixes = []
        for suffix in layer_tensors(kind, experts if i >= dense else 0):
            check(prefix + suffix, expected)
            checked += 1
            if i == layer and (".experts." not in suffix or ".experts.0." in suffix):
                suffixes.append(suffix)
        if i == layer:
            report["layer"] = {"prefix": prefix, "attention": kind, "shard": expected,
                               "tensor_suffixes": suffixes, "expert_example": 0 if i >= dense else None}

    for key in weights("language_model.", "model.embed_tokens model.norm lm_head "
                       "model.output_attn_res_norm model.output_attn_res_proj"):
        check(key, shard(count + 1))
        checked += 1
    for key in weights("mm_projector.", "proj.0 proj.2 post_norm"):
        check(key, shard(count + 2))
        checked += 1
    check("vision_tower.patch_embed.proj.weight", shard(count + 3))
    for key in mapping:
        if key.startswith("vision_tower."):
            check(key, shard(count + 3))
            checked += 1
    if checked != len(mapping):
        raise ValueError("Unexpected tensor outside the supported layout")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("draft_dir", type=Path)
    parser.add_argument("--layer", type=int, help="Show one zero-based decoder layer and its first expert")
    args = parser.parse_args()
    try:
        lines = MANIFEST.read_text(encoding="utf-8").splitlines()
        hashes = {name: digest for digest, name in (line.split() for line in lines)}
        model = read_checked(args.model_dir / "config.json", hashes["model/config.json"])
        draft = read_checked(args.draft_dir / "config.json", hashes["draft/config.json"])
        index_name = "model.safetensors.index.json"
        index = read_checked(args.model_dir / index_name, hashes["model/" + index_name])
        print(json.dumps(inspect_layout(model, index, draft, args.layer), indent=2))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
