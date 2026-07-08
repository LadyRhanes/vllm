"""
Fast, minimal check: does Qwen2RotaryEmbedding's attention_scaling or
rope_type differ between old and new models' layer 0?

Run this standalone — reuses the same build_old_model/build_new_model_matching
functions from verify_restructure.py to avoid rebuilding everything twice.
"""

import torch
from verify_restructure import build_old_model, build_new_model_matching

print("Building models (reusing existing build functions)...")
old_model = build_old_model()
new_model = build_new_model_matching(old_model)

old_rotary = old_model.base_model.model.layers[0].rotary_emb
new_rotary = new_model.model.layers[0].rotary_emb

print("\n" + "=" * 60)
print("ROTARY EMBEDDING ATTRIBUTE CHECK — layer 0")
print("=" * 60)

old_scaling = getattr(old_rotary, "attention_scaling", "MISSING")
new_scaling = getattr(new_rotary, "attention_scaling", "MISSING")
print(f"OLD attention_scaling: {old_scaling}")
print(f"NEW attention_scaling: {new_scaling}")

old_rope_type = getattr(old_rotary, "rope_type", "MISSING")
new_rope_type = getattr(new_rotary, "rope_type", "MISSING")
print(f"OLD rope_type: {old_rope_type}")
print(f"NEW rope_type: {new_rope_type}")

old_max_seq = getattr(old_rotary, "max_seq_len_cached", "MISSING")
new_max_seq = getattr(new_rotary, "max_seq_len_cached", "MISSING")
print(f"OLD max_seq_len_cached: {old_max_seq}")
print(f"NEW max_seq_len_cached: {new_max_seq}")

old_orig_max_seq = getattr(old_rotary, "original_max_seq_len", "MISSING")
new_orig_max_seq = getattr(new_rotary, "original_max_seq_len", "MISSING")
print(f"OLD original_max_seq_len: {old_orig_max_seq}")
print(f"NEW original_max_seq_len: {new_orig_max_seq}")

# Direct check: actually run rotary_emb forward and compare cos/sin output
print("\n" + "-" * 60)
print("Direct cos/sin output comparison")
print("-" * 60)
dummy_x = torch.zeros(1, 10, old_model.config.hidden_size, dtype=torch.bfloat16, device=old_model.device)
position_ids = torch.arange(10, device=old_model.device).unsqueeze(0)

with torch.no_grad():
    old_cos, old_sin = old_rotary(dummy_x, position_ids)
    new_cos, new_sin = new_rotary(dummy_x.to(new_model.device), position_ids.to(new_model.device))

cos_diff = (old_cos.float() - new_cos.float()).abs().max().item()
sin_diff = (old_sin.float() - new_sin.float()).abs().max().item()
print(f"cos max diff: {cos_diff:.8f}")
print(f"sin max diff: {sin_diff:.8f}")

if cos_diff > 1e-6 or sin_diff > 1e-6:
    print("\n⚠️  CONFIRMED — cos/sin actually differ. This IS the bug.")
    if old_scaling != new_scaling:
        print(f"    Root cause: attention_scaling differs ({old_scaling} vs {new_scaling})")
    if old_rope_type != new_rope_type:
        print(f"    Root cause: rope_type differs ({old_rope_type} vs {new_rope_type})")
else:
    print("\n✅ cos/sin match exactly — rotary embedding is NOT the bug, look elsewhere.")
print("=" * 60)