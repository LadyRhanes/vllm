"""
Two-part check, going one level deeper than isolate_layer_0_divergence.py:

1. Does hidden_states ENTERING layer 0 (right after embed_tokens, before
   input_layernorm) already differ between old and new? If yes, the bug is
   upstream of layer 0 entirely (embedding table, or the model_forward
   plumbing before the decoder loop) — not inside attention at all.

2. If the input matches, hook q_proj/k_proj/v_proj/o_proj DIRECTLY (raw
   nn.Linear outputs, before RoPE is applied) to see exactly which
   projection is the first place old and new disagree, despite identical
   weights and identical input.
"""

import torch
from transformers import AutoTokenizer

from verify_restructure import build_old_model, build_new_model_matching, conf


def unwrap(output):
    return output[0] if isinstance(output, tuple) else output


def main():
    print("Building OLD model...")
    old_model = build_old_model()
    print("Building NEW model...")
    new_model = build_new_model_matching(old_model)

    tokenizer = AutoTokenizer.from_pretrained(conf.MODEL_ID, trust_remote_code=True)
    text = "def fibonacci(n):"
    inputs = tokenizer(text, return_tensors="pt").to(old_model.device)

    old_layer0 = old_model.base_model.model.layers[0]
    new_layer0 = new_model.model.layers[0]
    old_attn = old_layer0.self_attn.base_attn if getattr(old_layer0, "_has_attn_lora", False) else old_layer0.self_attn
    new_attn = new_layer0.self_attn.base_attn if getattr(new_layer0, "_has_attn_lora", False) else new_layer0.self_attn

    captured_old, captured_new = {}, {}
    handles = []

    # ── PART 1: hidden_states entering layer 0 (pre-hook) ────────────────
    def register_prehook(module, store, key):
        def hook(mod, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            if hs is not None:
                store[key] = hs.detach().float().clone()
        return module.register_forward_pre_hook(hook, with_kwargs=True)

    handles.append(register_prehook(old_layer0, captured_old, "layer0_input"))
    handles.append(register_prehook(new_layer0, captured_new, "layer0_input"))

    # ── PART 2: raw Q/K/V/O projection outputs (before RoPE) ─────────────
    def register_posthook(module, store, key):
        def hook(mod, inputs, output):
            store[key] = unwrap(output).detach().float().clone()
        return module.register_forward_hook(hook)

    for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        if hasattr(old_attn, name) and hasattr(new_attn, name):
            handles.append(register_posthook(getattr(old_attn, name), captured_old, name))
            handles.append(register_posthook(getattr(new_attn, name), captured_new, name))
        else:
            print(f"⚠️  {name} not found on one or both attention modules — skipping")

    print("\nRunning forward passes (hooks capturing input + Q/K/V/O)...")
    with torch.no_grad():
        old_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        new_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])

    for h in handles:
        h.remove()

    def compare(key, label):
        if key not in captured_old or key not in captured_new:
            print(f"{label:<20} — hook did not fire on both models, skipping")
            return
        o, n = captured_old[key], captured_new[key]
        if o.shape != n.shape:
            print(f"{label:<20} SHAPE MISMATCH old={tuple(o.shape)} new={tuple(n.shape)}")
            return
        diff = (o - n).abs().max().item()
        match = torch.allclose(o, n, atol=1e-3, rtol=1e-3)
        print(f"{label:<20} max diff={diff:<12.8f} match={match}")
        return diff, match

    print("\n" + "=" * 60)
    print("PRE-ATTENTION INPUT + RAW PROJECTION COMPARISON — layer 0")
    print("=" * 60)
    input_result = compare("layer0_input", "Layer 0 INPUT (embed)")
    q_result = compare("q_proj", "q_proj raw output")
    k_result = compare("k_proj", "k_proj raw output")
    v_result = compare("v_proj", "v_proj raw output")
    o_result = compare("o_proj", "o_proj raw output (final)")
    print("=" * 60)

    print("\nINTERPRETATION")
    print("-" * 60)
    if input_result and not input_result[1]:
        print("⚠️  Divergence is present BEFORE layer 0 even runs — the bug is")
        print("    upstream: embed_tokens weights, or something in model_forward's")
        print("    plumbing before the decoder loop starts. NOT an attention bug.")
    elif input_result and input_result[1]:
        print("✅ Layer 0 input matches exactly — embed_tokens and pre-layer")
        print("   plumbing are clean. Whatever's wrong is genuinely inside")
        print("   attention computation itself, despite identical weights+input.")
        if q_result and not q_result[1]:
            print("⚠️  q_proj ALREADY differs, despite identical weights and identical")
            print("    input. With deterministic algorithms this shouldn't happen for")
            print("    a plain matmul — check whether q_proj's weight tensor in NEW")
            print("    is truly the same OBJECT/storage as expected, or whether some")
            print("    later step (e.g. the .to(dtype) call, or a hidden .contiguous()")
            print("    /view() difference) subtly altered it after the copy.")
        elif q_result and q_result[1] and k_result and not k_result[1]:
            print("⚠️  q_proj matches but k_proj differs — points at something")
            print("    specific to k_proj's construction/copy, or (if GQA) the")
            print("    num_key_value_heads reshape path specifically.")
        elif all(r and r[1] for r in [q_result, k_result, v_result] if r):
            print("✅ Q/K/V all match — divergence must appear during the actual")
            print("   attention math (RoPE application, softmax, or o_proj) rather")
            print("   than the input projections themselves.")


if __name__ == "__main__":
    main()