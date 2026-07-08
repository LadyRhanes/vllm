"""
Quick check: does vLLM accept our patched LoraMoeModel via the
Transformers backend?

This does NOT require the full merged/reshaped checkpoint from
merge_lora_experts.py yet — it just tests whether vLLM's loading
machinery recognizes and accepts the model's structure at all.

If this fails, Path A (Transformers backend) isn't viable and we need
Path B (full native vLLM model registration).
"""

from vllm import LLM

# Already confirmed to reload correctly via AutoModelForCausalLM.from_pretrained
# (trust_remote_code=True) in a fresh subprocess — good first smoke test before
# pointing this at a real trained/merged checkpoint.
MODEL_PATH = "verify_restructure_output"  # <-- update to a real trained checkpoint later


def main():
    print(f"Attempting to load {MODEL_PATH} with vLLM (Transformers backend)...")
    try:
        llm = LLM(
            model=MODEL_PATH,
            task="generate",             # explicit, matches vLLM's documented
                                          # Transformers-fallback usage pattern
            trust_remote_code=True,
            model_impl="transformers",   # force vLLM's generic HF fallback backend,
                                          # rather than letting it try (and fail) to
                                          # match "lora_moe" against its native
                                          # architecture registry first
            dtype="bfloat16",
            gpu_memory_utilization=0.85,
        )
    except TypeError as e:
        if "model_impl" in str(e):
            print("⚠️  This vLLM version doesn't recognize `model_impl` — falling back")
            print("    to plain trust_remote_code loading without forcing the backend.")
            try:
                llm = LLM(model=MODEL_PATH, task="generate", trust_remote_code=True, dtype="bfloat16")
            except Exception as e2:
                print(f"❌ vLLM failed to load the model:\n{e2}")
                print("\nThis means Path A (Transformers backend) isn't working as-is.")
                print("Next step would be Path B: full native vLLM model registration.")
                return
        else:
            raise
    except Exception as e:
        print(f"❌ vLLM failed to load the model:\n{e}")
        print("\nThis means Path A (Transformers backend) isn't working as-is.")
        print("Next step would be Path B: full native vLLM model registration.")
        return

    print("✅ Model loaded successfully. Checking which backend was used...")
    llm.apply_model(lambda model: print(f"  model class inside vLLM: {type(model)}"))
    print("\nIf the printed class is `TransformersForCausalLM` (or similar), Path A")
    print("is confirmed working.")

    print("\nRunning a quick generation test...")
    output = llm.generate(["def fibonacci(n):"])
    print("Generated output:")
    print(output[0].outputs[0].text)


if __name__ == "__main__":
    main()