import torch
from verify_restructure import build_old_model, build_new_model_matching

old_model = build_old_model()
new_model = build_new_model_matching(old_model)

old_rotary = old_model.base_model.model.layers[0].rotary_emb
new_rotary = new_model.model.layers[0].rotary_emb

# Whatever config object each rotary_emb actually holds a reference to
old_cfg = old_rotary.config if hasattr(old_rotary, "config") else old_model.base_model.config
new_cfg = new_rotary.config if hasattr(new_rotary, "config") else new_model.config

fields_to_check = [
    "rope_theta", "head_dim", "hidden_size", "num_attention_heads",
    "partial_rotary_factor", "rope_scaling", "max_position_embeddings",
]

print("=" * 60)
print("CONFIG FIELD COMPARISON — rotary-embedding-relevant fields")
print("=" * 60)
for f in fields_to_check:
    old_val = getattr(old_cfg, f, "MISSING")
    new_val = getattr(new_cfg, f, "MISSING")
    marker = "⚠️  DIFFERS" if old_val != new_val else "✅ matches"
    print(f"{marker}  {f}: old={old_val}  new={new_val}")
print("=" * 60)