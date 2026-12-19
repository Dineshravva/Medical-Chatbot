
import torch
from transformers import AutoModelForCausalLM
from peft import PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading base model...")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    use_kernels=False
)

print("Configuring Prompt Tuning...")

config = PromptTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    prompt_tuning_init=PromptTuningInit.RANDOM,
    num_virtual_tokens=20
)

model = get_peft_model(model, config)

model.print_trainable_parameters()

print("\nPrompt Tuning setup successful!")
