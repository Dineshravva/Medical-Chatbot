
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments
)
from peft import (
    PromptTuningConfig,
    PromptTuningInit,
    TaskType,
    get_peft_model
)
from data_collator import collate_batch

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading tokenized dataset...")
dataset = load_from_disk("data/processed/tokenized")

# Small test dataset
train_data = dataset["train"].select(range(500))
val_data = dataset["validation"].select(range(100))

print("Loading base model...")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
    device_map="auto",
    use_kernels=False
)

# Enable gradient flow through frozen model
model.enable_input_require_grads()

config = PromptTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    prompt_tuning_init=PromptTuningInit.RANDOM,
    num_virtual_tokens=20
)

model = get_peft_model(model, config)
model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir="outputs/prompt_tuning_test",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=0.001,
    fp16=True,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="no",
    logging_steps=10,
    report_to="none",
    dataloader_pin_memory=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
    data_collator=collate_batch
)

print("\nStarting Prompt Tuning test...")
trainer.train()

print("\nSaving Prompt Tuning adapter...")
model.save_pretrained("outputs/prompt_tuning_test/adapter")

print("Adapter saved successfully!")
print("\nPrompt Tuning test completed!")
