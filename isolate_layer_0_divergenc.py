"""
Isolate WHERE inside layer 0 old and new models start to diverge:
attention block output vs. full-layer (post-MoE) output.

Uses forward hooks so we don't need to touch modelling.py's internals —
just attach to self_attn and the full layer module, capture their raw
outputs during a single forward pass, and diff them directly.

Run this from the same directory as verify_restructure.py (it imports
build_old_model / build_new_model_matching / conf / CONFIG_KWARGS from it).
"""

import torch
from transformers import AutoTokenizer

from verify_restructure import (
    build_old_model,
    build_new_model_matching,
    conf,
)


def unwrap(output):
    """Module outputs are often tuples (hidden_states, ...extra). Grab the tensor."""
    if isinstance(output, tuple):
        return output[0]
    return output


def register_capture_hook(module, store, key):
    def hook(mod, inputs, output):
        store[key] = unwrap(output).detach().float().clone()
    return module.register_forward_hook(hook)


def get_layer0_and_attn(model, is_old):
    # Matches the attribute paths already used in verify_restructure.py
    layer0 = model.base_model.model.layers[0] if is_old else model.model.layers[0]
    has_attn_lora = getattr(layer0, "_has_attn_lora", False)
    attn_module = layer0.self_attn.base_attn if has_attn_lora else layer0.self_attn
    return layer0, attn_module


def main():
    print("Building OLD model...")
    old_model = build_old_model()
    print("Building NEW model (weights copied from OLD)...")
    new_model = build_new_model_matching(old_model)

    tokenizer = AutoTokenizer.from_pretrained(conf.MODEL_ID, trust_remote_code=True)
    text = "def fibonacci(n):"
    inputs = tokenizer(text, return_tensors="pt").to(old_model.device)

    old_layer0, old_attn = get_layer0_and_attn(old_model, is_old=True)
    new_layer0, new_attn = get_layer0_and_attn(new_model, is_old=False)

    # Also try to grab the MoE block directly, if it exists as a distinct
    # submodule, so we can capture its output too (not just infer it from
    # full-layer minus attention).
    old_moe = getattr(old_layer0, "lora_moe_block", None)
    new_moe = getattr(new_layer0, "lora_moe_block", None)
    old_router = getattr(old_moe, "router", None) if old_moe is not None else None
    new_router = getattr(new_moe, "router", None) if new_moe is not None else None

    captured_old, captured_new = {}, {}
    handles = []

    handles.append(register_capture_hook(old_attn, captured_old, "attn"))
    handles.append(register_capture_hook(new_attn, captured_new, "attn"))
    handles.append(register_capture_hook(old_layer0, captured_old, "full_layer"))
    handles.append(register_capture_hook(new_layer0, captured_new, "full_layer"))

    if old_moe is not None and new_moe is not None:
        handles.append(register_capture_hook(old_moe, captured_old, "moe"))
        handles.append(register_capture_hook(new_moe, captured_new, "moe"))
    else:
        print("⚠️  Could not find `lora_moe_block` directly on layer0 for one or both "
              "models — will only compare attention output vs full-layer output.")

    if old_router is not None and new_router is not None:
        # DispatchMoERouter.forward returns (output_flat, router_logits) per
        # peft_experts.py — capture both via hook so router dispatch can be
        # isolated separately from the rest of the MoE block.
        def register_router_hook(module, store, key):
            def hook(mod, inputs, output):
                if isinstance(output, tuple):
                    store[f"{key}_out"] = output[0].detach().float().clone()
                    if len(output) > 1 and isinstance(output[1], torch.Tensor):
                        store[f"{key}_logits"] = output[1].detach().float().clone()
                else:
                    store[f"{key}_out"] = output.detach().float().clone()
            return module.register_forward_hook(hook)

        handles.append(register_router_hook(old_router, captured_old, "router"))
        handles.append(register_router_hook(new_router, captured_new, "router"))
    else:
        print("⚠️  Could not find `lora_moe_block.router` directly — skipping "
              "router-only isolation (upload peft_experts.py for finer-grained checks).")

    print("\nRunning single forward pass on OLD model (hooks capturing layer 0)...")
    with torch.no_grad():
        old_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])

    print("Running single forward pass on NEW model (hooks capturing layer 0)...")
    with torch.no_grad():
        new_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])

    for h in handles:
        h.remove()

    print("\n" + "=" * 60)
    print("LAYER 0 SUB-BLOCK COMPARISON")
    print("=" * 60)

    def compare(key, label):
        if key not in captured_old or key not in captured_new:
            print(f"{label:<28} — hook did not fire on both models, skipping")
            return
        o, n = captured_old[key], captured_new[key]
        if o.shape != n.shape:
            print(f"{label:<28} SHAPE MISMATCH old={tuple(o.shape)} new={tuple(n.shape)}")
            return
        diff = (o - n).abs().max().item()
        match = torch.allclose(o, n, atol=1e-3, rtol=1e-3)
        print(f"{label:<28} max diff={diff:<12.6f} match={match}")
        return diff, match

    attn_result = compare("attn", "Attention block output")
    router_out_result = compare("router_out", "Router dispatch output")
    router_logits_result = compare("router_logits", "Router logits")
    moe_result = compare("moe", "MoE block output (raw)")
    full_result = compare("full_layer", "Full layer output")

    print("=" * 60)
    print("\nINTERPRETATION")
    print("-" * 60)
    if attn_result and not attn_result[1]:
        print("⚠️  Divergence is ALREADY present right after the attention block.")
        print("    That contradicts the 'attn implementation now forced identical'")
        print("    result unless something else differs upstream (e.g. RoPE,")
        print("    causal mask construction, or QKV projection itself). Worth")
        print("    diffing the causal mask tensors and rotary embeddings next.")
    elif attn_result and attn_result[1]:
        print("✅ Attention block output MATCHES between old and new.")
        if router_logits_result and not router_logits_result[1]:
            print("⚠️  Router LOGITS already differ before dispatch — meaning the")
            print("    routing decision itself (which experts get chosen) may not")
            print("    even be the same between old and new. Check whether the")
            print("    router's linear layer weights were actually copied (they")
            print("    should be part of lora_moe_block's state_dict, but worth")
            print("    confirming router.gate/router.linear specifically).")
        elif router_logits_result and router_logits_result[1]:
            print("✅ Router logits match — same routing decision both times.")
            if router_out_result and not router_out_result[1]:
                print("⚠️  But router DISPATCH OUTPUT differs even with identical logits")
                print("    and identical expert weights. This is the strongest evidence")
                print("    yet for the index_add_/expert-order non-associativity theory —")
                print("    same routing decision, same weights, different accumulation")
                print("    order producing different floating-point sums.")
        if moe_result and not moe_result[1]:
            print("⚠️  But the MoE block output does NOT match — this narrows the bug")
            print("    down to the MoE dispatch/routing/expert-combination logic")
            print("    specifically (e.g. non-deterministic expert iteration order")
            print("    from torch.unique() + index_add_ non-associativity, as")
            print("    suspected). Next step: log `active_experts` order and each")
            print("    expert's per-token contribution old vs new to confirm.")
        elif moe_result and moe_result[1]:
            print("✅ MoE block output also matches on its own — yet full_layer")
            print("   differs (if it does), which would point to how attention")
            print("   output + MoE output are being COMBINED (e.g. residual add")
            print("   order, dtype upcast/downcast around the residual, or a")
            print("   layernorm applied in a different place/order).")
        else:
            print("   (Could not isolate MoE block directly — see full_layer result.)")

    if full_result:
        print(f"\nFull layer 0 output match: {full_result[1]} (max diff: {full_result[0]:.6f})")


if __name__ == "__main__":
    main()