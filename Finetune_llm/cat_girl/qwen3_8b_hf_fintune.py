# huggingface fintune for qwen3.8b

import torch
from datasets import load_dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig


# 1. 模型 & tokenizer（Hugging Face Transformers）
model_name = "unsloth/Qwen3-8B"   # 如果你有别的 Qwen3-8B HuggingFace 仓库，也可以改这里

# 4bit 量化配置（对标原来 load_in_4bit=True）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(model_name)

# 有的 Qwen 模型没有设置 pad_token，这里补一下
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
)

# 2. 配置 LoRA (PEFT) —— 对标你的 FastLanguageModel.get_peft_model
lora_config = LoraConfig(
    r=32,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

model = get_peft_model(model, lora_config)

# gradient checkpointing 近似对应 use_gradient_checkpointing="unsloth"
model.gradient_checkpointing_enable()
model.config.use_cache = False  # 通常和 gradient checkpointing 搭配关闭 cache


# 3. 加载数据集 & 应用 chat template
dataset = load_dataset(
    "json",
    data_files="data/nekoqa_small.json",   # 你的数据路径
    split="train"
)

def format_conversation(example):
    return {
        "conversations": [
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["output"]},
        ]
    }

dataset = dataset.map(format_conversation)

# 使用 tokenizer 的 chat_template 转成纯文本
dataset_text = tokenizer.apply_chat_template(
    dataset["conversations"],
    tokenize=False,
    add_generation_prompt=False,  # 一般 SFT 不加 generation_prompt
)

dataset = dataset.add_column("text", dataset_text)


# 4. SFTTrainer（还是 Hugging Face TRL）
training_args = SFTConfig(
    dataset_text_field="text",
    max_seq_length=2048,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=4,
    warmup_steps=5,
    max_steps=150,
    learning_rate=2e-4,
    logging_steps=1,
    optim="adamw_8bit",        # 需要 bitsandbytes 支持
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    report_to="none",
    bf16=True,                 # 如果你的 GPU 支持 bfloat16，建议开；否则可以改成 fp16=True
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    eval_dataset=None,
    args=training_args,
)

trainer_stats = trainer.train()
