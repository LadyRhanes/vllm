"""
Test whether the old-vs-new divergence is explained by GPU/bf16 kernel
nondeterminism rather than a real logic bug.

Forces PyTorch's deterministic mode BEFORE building either model (must be
set before any CUDA context / kernel selection happens), then reruns the
same comparisons as verify_restructure.py.

If max diffs drop to ~0 under deterministic mode, the earlier "old vs new"
and "old vs itself" gaps were kernel-selection noise, not an architecture
bug — the restructure is correct. If diffs persist even here, that's real
evidence of an actual logic difference somewhere.
"""

import os
# Must be set before torch touches CUDA
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
torch.use_deterministic_algorithms(True, warn_only=True)

from transformers import AutoTokenizer

from verify_restructure import build_old_model, build_new_model_matching, conf


def main():
    print(f"torch.are_deterministic_algorithms_enabled(): "
          f"{torch.are_deterministic_algorithms_enabled()}")

    print("\nBuilding OLD model (deterministic mode on)...")
    old_model = build_old_model()
    print("Building NEW model (deterministic mode on)...")
    new_model = build_new_model_matching(old_model)

    tokenizer = AutoTokenizer.from_pretrained(conf.MODEL_ID, trust_remote_code=True)
    text = "def fibonacci(n):"
    inputs = tokenizer(text, return_tensors="pt").to(old_model.device)

    # ── control test: old model vs itself ───────────────────────────────────
    with torch.no_grad():
        out1 = old_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        logits1 = out1.logits if hasattr(out1, "logits") else out1[0]
        out2 = old_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        logits2 = out2.logits if hasattr(out2, "logits") else out2[0]

    self_diff = (logits1.float() - logits2.float()).abs().max().item()
    print(f"\n[DETERMINISTIC MODE] OLD model vs itself, max diff: {self_diff:.6f}")

    # ── old vs new ───────────────────────────────────────────────────────────
    with torch.no_grad():
        new_out = new_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        new_logits = new_out.logits if hasattr(new_out, "logits") else new_out[0]

    cross_diff = (logits1.float() - new_logits.float()).abs().max().item()
    match = torch.allclose(logits1, new_logits, atol=1e-3, rtol=1e-3)
    print(f"[DETERMINISTIC MODE] OLD vs NEW, max diff: {cross_diff:.6f}  match={match}")

    print("\n" + "=" * 60)
    if self_diff < 1e-6 and cross_diff > 1e-3:
        print("⚠️  OLD model is now perfectly deterministic against itself, but")
        print("    OLD vs NEW still differs meaningfully — this IS a real logic")
        print("    difference somewhere, not kernel noise. Keep chasing with the")
        print("    layer0 isolation script.")
    elif self_diff > 1e-6 and abs(self_diff - cross_diff) < cross_diff * 0.5:
        print("✅ Self-comparison diff is in the same ballpark as old-vs-new diff,")
        print("   even in deterministic mode — this points to something inherent")
        print("   to the bf16 numerics/model itself (not GPU kernel selection),")
        print("   possibly still worth chasing, but NOT a 'new architecture is")
        print("   wrong' story specifically.")
    elif self_diff < 1e-6 and cross_diff < 1e-3:
        print("✅ Both diffs collapsed to ~0 under deterministic mode — CONFIRMED:")
        print("   the earlier mismatches were GPU/bf16 kernel nondeterminism, not")
        print("   a real bug. The restructured architecture is correct.")
    else:
        print(f"Inconclusive — self_diff={self_diff:.6f}, cross_diff={cross_diff:.6f}.")
        print("Compare these numbers manually against the non-deterministic run.")
    print("=" * 60)


if __name__ == "__main__":
    main()