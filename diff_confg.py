"""
Check whether config gets silently mutated during NEW model construction
(super().__init__(config) inside LoraMoeForCausalLM), the same class of bug
as the earlier _attn_implementation eager->sdpa discovery — just possibly
affecting RoPE (rope_theta / rope_scaling / head_dim) this time instead.

Compares:
1. Every key in old vs new model's config.to_dict()
2. The actual inv_freq buffer inside layer 0's rotary_emb (the tensor that
   directly drives Q/K rotation — if THIS differs, that's the smoking gun,
   independent of whatever config key caused it)
"""

import torch

from verify_restructure import build_old_model, build_new_model_matching


def main():
    print("Building OLD model...")
    old_model = build_old_model()
    print("Building NEW model...")
    new_model = build_new_model_matching(old_model)

    old_config = old_model.base_model.config
    new_config = new_model.config

    old_dict = old_config.to_dict()
    new_dict = new_config.to_dict()

    all_keys = sorted(set(old_dict.keys()) | set(new_dict.keys()))

    print("\n" + "=" * 60)
    print("FULL CONFIG DIFF")
    print("=" * 60)
    any_diff = False
    for k in all_keys:
        ov = old_dict.get(k, "<MISSING>")
        nv = new_dict.get(k, "<MISSING>")
        if ov != nv:
            any_diff = True
            print(f"⚠️  {k:<30} OLD={ov!r}   NEW={nv!r}")
    if not any_diff:
        print("✅ No differences found in config.to_dict() at all.")
    print("=" * 60)

    # ── direct inv_freq buffer comparison ────────────────────────────────
    old_layer0 = old_model.base_model.model.layers[0]
    new_layer0 = new_model.model.layers[0]

    old_rotary = getattr(old_layer0, "rotary_emb", None)
    new_rotary = getattr(new_layer0, "rotary_emb", None)

    print("\n" + "=" * 60)
    print("ROTARY EMBEDDING (inv_freq) COMPARISON — layer 0")
    print("=" * 60)
    if old_rotary is None or new_rotary is None:
        print("⚠️  Could not find rotary_emb on one or both layer0 modules.")
    else:
        old_inv_freq = getattr(old_rotary, "inv_freq", None)
        new_inv_freq = getattr(new_rotary, "inv_freq", None)
        if old_inv_freq is None or new_inv_freq is None:
            print("⚠️  inv_freq buffer not found on one or both rotary_emb modules.")
        else:
            if old_inv_freq.shape != new_inv_freq.shape:
                print(f"⚠️  SHAPE MISMATCH: old={tuple(old_inv_freq.shape)} new={tuple(new_inv_freq.shape)}")
            else:
                print(f"old inv_freq dtype: {old_inv_freq.dtype}   new inv_freq dtype: {new_inv_freq.dtype}")
                if old_inv_freq.dtype != new_inv_freq.dtype:
                    print("⚠️  DTYPE MISMATCH ITSELF is likely the root cause — RoPE inv_freq")
                    print("    should stay float32 for precision even in a bf16 model. If one")
                    print("    side got cast to bf16 (e.g. via a blanket `.to(dtype)` call on")
                    print("    the whole model after construction), the rotation angles lose")
                    print("    precision and Q/K get rotated slightly wrong — deterministically,")
                    print("    with no weight difference required. This matches everything")
                    print("    measured so far (self-diff=0, attention diverges first).")
                diff = (old_inv_freq.float() - new_inv_freq.float()).abs().max().item()
                match = torch.allclose(old_inv_freq.float(), new_inv_freq.float(), atol=1e-8)
                print(f"inv_freq max diff (compared in float32): {diff:.10f}   match={match}")
                if not match:
                    print("⚠️  inv_freq buffers DIFFER — this directly explains the attention")
                    print("    block divergence. Check config.rope_theta / rope_scaling for the")
                    print("    two configs above to see exactly what value changed and why.")
                else:
                    print("✅ inv_freq buffers match exactly — RoPE itself is not the cause,")
                    print("   look at attention_scaling or other rotary_emb attributes next.")

        # also compare any other rotary_emb attributes/buffers directly,
        # in case attention_scaling or similar differs
        old_extra = {k: v for k, v in vars(old_rotary).items()
                     if not k.startswith("_") and k != "inv_freq" and not callable(v)}
        new_extra = {k: v for k, v in vars(new_rotary).items()
                     if not k.startswith("_") and k != "inv_freq" and not callable(v)}
        print("\nOther rotary_emb attributes:")
        for k in sorted(set(old_extra.keys()) | set(new_extra.keys())):
            ov = old_extra.get(k, "<MISSING>")
            nv = new_extra.get(k, "<MISSING>")
            if isinstance(ov, torch.Tensor) or isinstance(nv, torch.Tensor):
                same = torch.equal(ov, nv) if isinstance(ov, torch.Tensor) and isinstance(nv, torch.Tensor) else False
                print(f"  {k:<25} OLD={'<tensor>' if isinstance(ov, torch.Tensor) else ov}  "
                      f"NEW={'<tensor>' if isinstance(nv, torch.Tensor) else nv}  equal={same}")
            elif ov != nv:
                print(f"  ⚠️  {k:<25} OLD={ov!r}  NEW={nv!r}")
    print("=" * 60)


if __name__ == "__main__":
    main()