"""
LoraMoeConfig — restructured only as much as needed for vLLM's Transformers
backend (Path A) to work: a unique model_type + auto_map so
AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True) can find
and construct this class directly from a saved checkpoint, instead of
falling back to plain Qwen2ForCausalLM.

No behavior change from the current MoELoRA config otherwise — same fields,
same meaning, same values.
"""

from transformers import Qwen2Config


class LoraMoeConfig(Qwen2Config):
    # Unique model_type — NOT "qwen2". This is what makes vLLM/transformers
    # recognize this as its own architecture instead of loading it as plain
    # Qwen2ForCausalLM (which is exactly what broke Path A before).
    model_type = "lora_moe"

    # Tells transformers' Auto* classes where to find this config/model's
    # actual code when loading with trust_remote_code=True. The referenced
    # .py files must be saved alongside the checkpoint.
    auto_map = {
        "AutoConfig": "configuration_lora_moe.LoraMoeConfig",
        "AutoModelForCausalLM": "modelling.LoraMoeForCausalLM",
    }

    # vLLM's Transformers-backend compatibility check looks for this
    # attribute on the config class — without it, vLLM may reject the
    # model as "not compatible with vLLM" even if trust_remote_code
    # loading works fine on its own. Maps layer name patterns to tensor
    # parallel styles; same pattern Qwen2 itself uses, since our attention
    # projections are structurally identical to Qwen2's.
    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
    }

    def __init__(
        self,
        experts_rank: int = 8,
        attention_rank: int = 32,
        experts_scale: float = 1.0,
        num_experts_per_tok: int = 2,
        num_local_experts: int = 8,
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.001,
        use_attention_lora: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.experts_rank = experts_rank
        self.attention_rank = attention_rank
        self.experts_scale = experts_scale
        self.num_experts_per_tok = num_experts_per_tok
        self.num_local_experts = num_local_experts
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.use_attention_lora = use_attention_lora

        # IMPORTANT: class-level attributes (model_type, auto_map) are NOT
        # automatically included when PretrainedConfig.to_dict() builds
        # config.json — only instance attributes are. Without this explicit
        # assignment, auto_map silently never gets written to disk, and
        # AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)
        # falls back to looking up "lora_moe" in the standard model_type
        # registry, fails to find it, and raises exactly the
        # "does not recognize this architecture" error.
        self.auto_map = {
            "AutoConfig": "configuration_lora_moe.LoraMoeConfig",
            "AutoModelForCausalLM": "modelling.LoraMoeForCausalLM",
        } 