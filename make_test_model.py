from transformers import AutoModelForCausalLM
from configuration_lora_moe import LoraMoeConfig
from modelling import LoraMoeModel
from training_config import TrainingConfig

conf = TrainingConfig()
base_model = AutoModelForCausalLM.from_pretrained(conf.MODEL_ID, torch_dtype="bfloat16", trust_remote_code=True)

moe_config = LoraMoeConfig.from_pretrained(conf.MODEL_ID)
moe_config.experts_rank         = 8
moe_config.attention_rank       = 32
moe_config.experts_scale        = 1.0
moe_config.num_experts_per_tok  = 2
moe_config.num_local_experts    = 8
moe_config.output_router_logits = False
moe_config.router_aux_loss_coef = 0.001
moe_config.use_attention_lora   = False

moe_model = LoraMoeModel(base_model, moe_config)
moe_model.save_pretrained("test_model_output")

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(conf.MODEL_ID, trust_remote_code=True)
tokenizer.save_pretrained("test_model_output")