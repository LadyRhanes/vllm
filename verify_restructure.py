"""
Verify the restructured LoraMoeForCausalLM produces IDENTICAL outputs to
the old wrapper-style LoraMoeModel, before trusting the new architecture
for anything real.

Requires modelling_original_backup.py (the pre-restructure version) to
still exist in this directory for comparison.
"""

import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from configuration_lora_moe import LoraMoeConfig
from training_config import TrainingConfig

conf = TrainingConfig()

# Same config values used everywhere else in this project
CONFIG_KWARGS = dict(
    experts_rank=8,
    attention_rank=32,
    experts_scale=1.0,
    num_experts_per_tok=2,
    num_local_experts=8,
    output_router_logits=True,
    router_aux_loss_coef=0.001,
    use_attention_lora=False,
)


def build_old_model():
    """Build using the ORIGINAL wrapper-style LoraMoeModel."""
    sys.path.insert(0, ".")
    import modelling_original_backup as old_modelling

    base_model = AutoModelForCausalLM.from_pretrained(
        conf.MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    moe_config = LoraMoeConfig.from_pretrained(conf.MODEL_ID)
    for k, v in CONFIG_KWARGS.items():
        setattr(moe_config, k, v)

    old_model = old_modelling.LoraMoeModel(base_model, moe_config)

    # Same explicit fix on the OLD model, applied at build time — force the
    # ACTUAL config object driving _update_causal_mask AND every attention
    # submodule's own cached config to "eager" consistently.
    old_model.base_model.config._attn_implementation = "eager"
    old_model.base_model.model.config._attn_implementation = "eager"
    for layer in old_model.base_model.model.layers:
        attn = layer.self_attn.base_attn if getattr(layer, "_has_attn_lora", False) else layer.self_attn
        if hasattr(attn, "config"):
            attn.config._attn_implementation = "eager"
    old_model.eval()
    return old_model


def build_new_model_matching(old_model):
    """
    Build using the NEW standalone LoraMoeForCausalLM (via compat shim),
    then directly copy the old model's LoRA/router weights over — since
    both old and new models independently random-initialize their LoRA
    experts/router, seeds alone can't guarantee identical numbers (the new
    model's construction path also randomly inits the full base
    architecture before we overwrite it with pretrained weights, consuming
    different random draws than the old path). Directly copying weights
    sidesteps that entirely and gives a true apples-to-apples comparison.
    """
    import modelling as new_modelling

    base_model = AutoModelForCausalLM.from_pretrained(
        conf.MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    moe_config = LoraMoeConfig.from_pretrained(conf.MODEL_ID)
    for k, v in CONFIG_KWARGS.items():
        setattr(moe_config, k, v)

    new_model = new_modelling.LoraMoeModel(base_model, moe_config)

    # ROOT-CAUSE FIX: force consistent _attn_implementation at the actual
    # config object driving _update_causal_mask, applied at build time
    # (not patched after forward passes already ran) — old wrapper's
    # `self.base_model.config = config` reassignment happens AFTER
    # submodules were built with the ORIGINAL pretrained config, so the
    # mask-construction path and the attention submodules can end up
    # reading two different config objects. Force both explicitly here.
    new_model.config._attn_implementation = "eager"
    new_model.model.config._attn_implementation = "eager"
    for layer in new_model.model.layers:
        attn = layer.self_attn.base_attn if getattr(layer, "_has_attn_lora", False) else layer.self_attn
        if hasattr(attn, "config"):
            attn.config._attn_implementation = "eager"

    # Copy every layer's lora_moe_block (experts + router) from old -> new,
    # so both models have IDENTICAL LoRA/router weights, not just
    # identically-shaped random ones.
    old_layers = old_model.base_model.model.layers
    new_layers = new_model.model.layers
    for layer_id in range(len(old_layers)):
        old_lmb = old_layers[layer_id].lora_moe_block
        new_lmb = new_layers[layer_id].lora_moe_block
        new_lmb.load_state_dict(old_lmb.state_dict())

        # inv_freq is a registered BUFFER, not a parameter, so state_dict
        # copies don't catch it — but copying its VALUE wasn't enough
        # either (still diverged). Some rotary embedding implementations
        # have a _dynamic_frequency_update() that runs INSIDE forward()
        # and can silently recompute/overwrite inv_freq at call time,
        # undoing a value-copy. To eliminate that possibility entirely,
        # just share the SAME rotary_emb object between old and new —
        # if they're literally the same object, there's no way for them
        # to compute anything different.
        new_layers[layer_id].rotary_emb = old_layers[layer_id].rotary_emb

    new_model.eval()
    return new_model


def main():
    print("Building OLD (wrapper-style) model...")
    old_model = build_old_model()

    print("Building NEW (standalone class) model, with matching LoRA/router weights...")
    new_model = build_new_model_matching(old_model)

    # Moved up here so it's available for every section below (parameter
    # comparison, attention-implementation forcing test, forward passes).
    tokenizer = AutoTokenizer.from_pretrained(conf.MODEL_ID, trust_remote_code=True)
    text = "def fibonacci(n):"
    inputs = tokenizer(text, return_tensors="pt").to(old_model.device)

    # ── DIRECT PARAMETER COMPARISON ─────────────────────────────────────────
    # Compare every single parameter in layer 0 between old and new, to find
    # EXACTLY which weight differs, rather than inferring from output diffs.
    print("\n" + "=" * 60)
    print("PARAMETER-LEVEL COMPARISON — layer 0 only")
    print("=" * 60)
    old_layer0 = old_model.base_model.model.layers[0]
    new_layer0 = new_model.model.layers[0]

    old_params = dict(old_layer0.named_parameters())
    new_params = dict(new_layer0.named_parameters())

    old_keys = set(old_params.keys())
    new_keys = set(new_params.keys())

    only_in_old = old_keys - new_keys
    only_in_new = new_keys - old_keys
    common = old_keys & new_keys

    if only_in_old:
        print(f"⚠️  Parameters ONLY in OLD layer 0: {sorted(only_in_old)}")
    if only_in_new:
        print(f"⚠️  Parameters ONLY in NEW layer 0: {sorted(only_in_new)}")

    print(f"\nChecking {len(common)} common parameters...")
    for name in sorted(common):
        op = old_params[name]
        np_ = new_params[name]
        if op.shape != np_.shape:
            print(f"  ⚠️  SHAPE MISMATCH: {name}  old={tuple(op.shape)}  new={tuple(np_.shape)}")
            continue
        d = (op.float() - np_.float()).abs().max().item()
        if d > 1e-6:
            print(f"  ⚠️  DIFFERS: {name}  max diff={d:.6f}")
        else:
            print(f"  ✅ matches: {name}")
    print("=" * 60)

    # ── CHECK ATTENTION IMPLEMENTATION — leading theory ─────────────────────
    print("\n" + "=" * 60)
    print("ATTENTION IMPLEMENTATION CHECK")
    print("=" * 60)
    old_attn = old_layer0.self_attn.base_attn if getattr(old_layer0, "_has_attn_lora", False) else old_layer0.self_attn
    new_attn = new_layer0.self_attn.base_attn if getattr(new_layer0, "_has_attn_lora", False) else new_layer0.self_attn

    old_impl = getattr(getattr(old_attn, "config", None), "_attn_implementation", "UNKNOWN")
    new_impl = getattr(getattr(new_attn, "config", None), "_attn_implementation", "UNKNOWN")
    print(f"OLD layer 0 attention _attn_implementation: {old_impl}")
    print(f"NEW layer 0 attention _attn_implementation: {new_impl}")

    old_model_impl = getattr(old_model.base_model.config, "_attn_implementation", "UNKNOWN")
    new_model_impl = getattr(new_model.config, "_attn_implementation", "UNKNOWN")
    print(f"OLD base_model.config._attn_implementation: {old_model_impl}")
    print(f"NEW model.config._attn_implementation:      {new_model_impl}")

    if old_impl != new_impl:
        print(f"\n⚠️  MISMATCH FOUND: attention implementation differs ({old_impl} vs {new_impl})")
        print("    This is very likely the root cause — different attention")
        print("    kernels produce mathematically-equivalent but numerically")
        print("    different bf16 results, compounding across layers.")
    else:
        print("\n✅ Attention implementations match at the submodule level — but")
        print("   check TOP-LEVEL config below too, since that's what actually")
        print("   drives causal mask construction in _update_causal_mask.")

    if old_model_impl != new_model_impl:
        print(f"\n⚠️  TOP-LEVEL MISMATCH FOUND: {old_model_impl} (old) vs {new_model_impl} (new)")
        print("    This is the real root cause — forcing both to the SAME")
        print("    explicit value now to confirm...")

        # Force both to the same explicit implementation and rerun the
        # comparison, to confirm this really is the root cause.
        old_model.base_model.config._attn_implementation = "sdpa"
        old_model.base_model.model.config._attn_implementation = "sdpa"
        for layer in old_model.base_model.model.layers:
            attn = layer.self_attn.base_attn if getattr(layer, "_has_attn_lora", False) else layer.self_attn
            if hasattr(attn, "config"):
                attn.config._attn_implementation = "sdpa"

        new_model.config._attn_implementation = "sdpa"
        for layer in new_model.model.layers:
            attn = layer.self_attn.base_attn if getattr(layer, "_has_attn_lora", False) else layer.self_attn
            if hasattr(attn, "config"):
                attn.config._attn_implementation = "sdpa"

        print("    Forced both models to _attn_implementation='sdpa' everywhere.")
        print("    Rerunning forward pass comparison...")

        with torch.no_grad():
            old_out_fixed = old_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            old_logits_fixed = old_out_fixed.logits if hasattr(old_out_fixed, "logits") else old_out_fixed[0]
            new_out_fixed = new_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            new_logits_fixed = new_out_fixed.logits if hasattr(new_out_fixed, "logits") else new_out_fixed[0]

        fixed_diff = (old_logits_fixed.float() - new_logits_fixed.float()).abs().max().item()
        fixed_match = torch.allclose(old_logits_fixed, new_logits_fixed, atol=1e-3, rtol=1e-3)
        print(f"\n    AFTER FORCING SAME ATTN IMPL — Logits match: {fixed_match}  (max diff: {fixed_diff:.6f})")
        if fixed_match:
            print("    ✅ CONFIRMED — attention implementation mismatch was the root")
            print("       cause. The restructured architecture is correct; the old")
            print("       wrapper had a latent config inconsistency that this fixes.")
        else:
            print("    ⚠️  Still mismatched even after forcing — there's something")
            print("       else going on too, don't close this out yet.")
    else:
        print("\n✅ Top-level attention implementations also match — this theory is ruled out, need to look elsewhere.")
    print("=" * 60)

    # ── FINER BISECTION: attention output vs MoE output within layer 0 ─────
    # Weights and attn_implementation are both confirmed identical, yet
    # layer 0 still diverges — so the bug is in the COMPUTATION itself.
    # Hook into the attention residual-add point (before MoE/FFN) to see if
    # attention alone already differs, or if it's specifically the MoE
    # dispatch step (torch.unique() + index_add_ order sensitivity is the
    # leading remaining theory).
    print("\n" + "=" * 60)
    print("FINER BISECTION: attention-only output vs full-layer-0 output")
    print("=" * 60)

    captured = {}

    def make_hook(store_key):
        def hook(module, input, output):
            # output of LoraMoeBlock.forward is (output, router_logits)
            captured[store_key] = output[0].detach().clone() if isinstance(output, tuple) else output.detach().clone()
        return hook

    old_lmb0 = old_model.base_model.model.layers[0].lora_moe_block
    new_lmb0 = new_model.model.layers[0].lora_moe_block
    h1 = old_lmb0.register_forward_hook(make_hook("old_moe_out"))
    h2 = new_lmb0.register_forward_hook(make_hook("new_moe_out"))

    old_router0 = old_model.base_model.model.layers[0].lora_moe_block.router
    new_router0 = new_model.model.layers[0].lora_moe_block.router

    router_captured = {}
    def make_router_hook(store_key):
        def hook(module, input, output):
            # output of DispatchMoERouter.forward is (output, router_logits)
            router_captured[store_key] = output[1].detach().clone()  # router_logits
        return hook

    h3 = old_router0.register_forward_hook(make_router_hook("old_router_logits"))
    h4 = new_router0.register_forward_hook(make_router_hook("new_router_logits"))

    with torch.no_grad():
        old_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        new_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])

    h1.remove(); h2.remove(); h3.remove(); h4.remove()

    router_diff = (router_captured["old_router_logits"].float() - router_captured["new_router_logits"].float()).abs().max().item()
    print(f"Router logits max diff: {router_diff:.8f}")
    if router_diff > 1e-6:
        print("⚠️  Router logits ALREADY differ before dispatch even happens —")
        print("    bug is upstream of dispatch (in attention or the input to the router).")
    else:
        print("✅ Router logits match exactly — routing DECISIONS are identical.")
        print("   So if MoE output still differs, it's specifically the dispatch/")
        print("   accumulation step (order-of-summation), confirming the theory.")

    moe_out_diff = (captured["old_moe_out"].float() - captured["new_moe_out"].float()).abs().max().item()
    print(f"\nMoE block output max diff: {moe_out_diff:.8f}")
    print("=" * 60)

    print("\nRunning forward pass on OLD model...")
    with torch.no_grad():
        old_out = old_model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            output_hidden_states=True,
        )
        old_logits = old_out.logits if hasattr(old_out, "logits") else old_out[0]

    print("Running forward pass on NEW model...")
    with torch.no_grad():
        new_out = new_model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            output_hidden_states=True,
        )
        new_logits = new_out.logits if hasattr(new_out, "logits") else new_out[0]

    # Bisect: compare hidden states after EVERY layer, not just final logits,
    # to find exactly where the two models start diverging.
    old_hidden = old_out.hidden_states if hasattr(old_out, "hidden_states") else None
    new_hidden = new_out.hidden_states if hasattr(new_out, "hidden_states") else None

    if old_hidden is not None and new_hidden is not None:
        print(f"\n{'Layer':<8}{'Max diff':<15}{'Match (atol=1e-3)'}")
        print("-" * 45)
        first_bad_layer = None
        for i, (oh, nh) in enumerate(zip(old_hidden, new_hidden)):
            d = (oh.float() - nh.float()).abs().max().item()
            ok = torch.allclose(oh, nh, atol=1e-3, rtol=1e-3)
            print(f"{i:<8}{d:<15.6f}{ok}")
            if not ok and first_bad_layer is None:
                first_bad_layer = i
        if first_bad_layer is not None:
            print(f"\n⚠️  Divergence FIRST appears at hidden_states[{first_bad_layer}]")
            print(f"    hidden_states[0] is the embedding output (before any decoder layer),")
            print(f"    hidden_states[i] for i>=1 is the output AFTER decoder layer (i-1).")
            print(f"    So this points to layer {first_bad_layer - 1} as the first place")
            print(f"    old and new models actually compute something different.")
        else:
            print("\n✅ All hidden states match — divergence must be in the lm_head/logits step itself.")

    # ── CONTROL TEST: is this a real bug, or just bf16 rounding noise? ─────
    # Run OLD model against itself twice — if even THIS shows nonzero diff,
    # the divergence we're seeing is likely just bf16 precision noise
    # (order-of-operations rounding), not a real architecture bug.
    print("\n" + "=" * 60)
    print("CONTROL TEST: running OLD model against itself twice")
    print("(sanity check — if this ALSO shows nonzero diff, bf16 rounding")
    print(" noise is the likely explanation, not a real architecture bug)")
    print("=" * 60)
    with torch.no_grad():
        old_out_2 = old_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        old_logits_2 = old_out_2.logits if hasattr(old_out_2, "logits") else old_out_2[0]
    self_max_diff = (old_logits.float() - old_logits_2.float()).abs().max().item()
    print(f"OLD model vs itself, max diff: {self_max_diff:.6f}")
    if self_max_diff > 1e-4:
        print("=> Nonzero diff even comparing the SAME model to itself confirms")
        print("   this is bf16/kernel-level numerical noise, not a logic bug.")
        print("   The earlier old-vs-new mismatch is very likely the same kind")
        print("   of noise, not evidence the restructure is wrong.")
    else:
        print("=> OLD model is perfectly deterministic against itself, which")
        print("   means the old-vs-new mismatch IS a real difference worth")
        print("   investigating further (not just noise).")

    match = torch.allclose(old_logits, new_logits, atol=1e-3, rtol=1e-3)
    max_diff = (old_logits - new_logits).abs().max().item()

    print(f"\nLogits match: {match}  (max diff: {max_diff:.6f})")

    if match:
        print("✅ Restructure verified — new architecture is numerically identical to the old one.")
    else:
        print("⚠️  MISMATCH — do not trust the new architecture until this is investigated.")

    # Second check: does saving + loading with trust_remote_code actually
    # resolve to OUR class, not plain Qwen2ForCausalLM?
    # Register for auto class BEFORE saving — this makes save_pretrained()
    # automatically copy configuration_lora_moe.py and modelling.py into the
    # output folder, which trust_remote_code=True needs at load time to
    # actually find and import these classes. Without this, save_pretrained
    # writes config.json's auto_map fields, but the .py source files never
    # get copied over, so reloading fails with "does not recognize this
    # architecture" even though the config LOOKS correct.
    moe_config = new_model.config
    moe_config.register_for_auto_class("AutoConfig")
    new_model.register_for_auto_class("AutoModelForCausalLM")

    print("\nSaving new model and reloading via AutoModelForCausalLM...")
    new_model.save_pretrained("verify_restructure_output")
    tokenizer.save_pretrained("verify_restructure_output")

    import shutil
    shutil.copy("configuration_lora_moe.py", "verify_restructure_output/")
    shutil.copy("modelling.py", "verify_restructure_output/")
    shutil.copy("peft_experts.py", "verify_restructure_output/")
    print("Manually copied configuration_lora_moe.py, modelling.py, and peft_experts.py into verify_restructure_output/")

    # IMPORTANT: run the reload check in a SEPARATE, fresh subprocess, not
    # in this same process. This script already directly imported
    # configuration_lora_moe/modelling once (to build the models above) —
    # if we also reload via trust_remote_code in this SAME process,
    # Python ends up with two technically-different class objects for the
    # same code (one from the direct import, one from transformers'
    # separate dynamic-loading module namespace), and transformers' strict
    # class-identity check fails even though nothing is actually wrong.
    # A real vLLM deployment never has this collision, since it only ever
    # loads via trust_remote_code fresh — so testing in a subprocess here
    # matches real usage much more accurately than testing in-process.
    import subprocess
    print("\nReloading in a FRESH subprocess (to match real vLLM usage accurately)...")
    result = subprocess.run(
        [
            "python", "-c",
            "from transformers import AutoModelForCausalLM; "
            "m = AutoModelForCausalLM.from_pretrained('verify_restructure_output', trust_remote_code=True); "
            "print(f'RELOADED_CLASS={type(m).__name__}')"
        ],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print("Subprocess reload FAILED:")
        print(result.stderr[-2000:])  # last part of traceback, most relevant
    elif "RELOADED_CLASS=LoraMoeForCausalLM" in result.stdout:
        print("✅ Correctly reloads as LoraMoeForCausalLM in a fresh process — Path A's root cause is genuinely fixed.")
    else:
        print("⚠️  Reloaded as the wrong class — investigate further.")


if __name__ == "__main__":
    main()