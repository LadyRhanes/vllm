import torch
from verify_restructure import build_old_model, build_new_model_matching

old_model = build_old_model()
new_model = build_new_model_matching(old_model)

old_rotary = old_model.base_model.model.layers[0].rotary_emb
new_rotary = new_model.model.layers[0].rotary_emb

old_inv_freq = old_rotary.inv_freq
new_inv_freq = new_rotary.inv_freq

print(f"OLD inv_freq dtype: {old_inv_freq.dtype}, device: {old_inv_freq.device}, shape: {old_inv_freq.shape}")
print(f"NEW inv_freq dtype: {new_inv_freq.dtype}, device: {new_inv_freq.device}, shape: {new_inv_freq.shape}")

diff = (old_inv_freq.float() - new_inv_freq.float()).abs().max().item()
print(f"inv_freq max diff: {diff:.10f}")

if diff > 1e-9:
    print("⚠️  inv_freq buffer itself differs — this is the root cause.")
else:
    print("✅ inv_freq matches exactly.")

# Check the dtype cos/sin actually get computed/returned in
dummy_x = torch.zeros(1, 10, old_model.config.hidden_size, dtype=torch.bfloat16, device=old_model.device)
position_ids = torch.arange(10, device=old_model.device).unsqueeze(0)
with torch.no_grad():
    old_cos, old_sin = old_rotary(dummy_x, position_ids)
    new_cos, new_sin = new_rotary(dummy_x.to(new_model.device), position_ids.to(new_model.device))

print(f"\nOLD cos dtype: {old_cos.dtype}")
print(f"NEW cos dtype: {new_cos.dtype}")

# Print a few actual raw values side by side to see where they diverge
print("\nFirst 5 values of cos[0,0,:5]:")
print(f"  OLD: {old_cos[0,0,:5].float().tolist()}")
print(f"  NEW: {new_cos[0,0,:5].float().tolist()}")