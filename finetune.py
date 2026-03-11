import json
import torch
import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType

# --- 配置 ---
# 获取当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "Qwen", "Qwen3-0___6B")
DATA_PATH = os.path.join(SCRIPT_DIR, "medical_finetune_data.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_qwen_lora")

def main():
    print(f"Loading model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    # Qwen 的 pad_token 通常是 end_of_text_token 或者 none，这里显式指定一下以防万一
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        # attn_implementation="flash_attention_2" # 如果显卡支持(RTX30/40系列)，取消注释可加速
    )

    # --- LoRA 配置 ---
    print("Configuring LoRA...")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,              # LoRA 秩，越大参数越多
        lora_alpha=32,    # alpha/r 比例
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"] # 针对 attention 层微调
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # --- 数据处理 ---
    print("Processing data...")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")

    def process_func(example):
        instruction = example["instruction"]
        input_text = example["input"]
        output_text = example["output"]
        
        # 构建 prompt
        # 格式: Instruction: ...\nInput: ...\nOutput: ...
        prompt = f"Instruction: {instruction}\nInput: {input_text}\nOutput: "
        # 加上 EOS token
        full_text = prompt + output_text + tokenizer.eos_token
        
        tokenized = tokenizer(
            full_text,
            max_length=512,
            truncation=True,
            padding="max_length"
        )
        
        input_ids = tokenized["input_ids"]
        labels = [-100] * len(input_ids)
        
        # 找到 prompt 结束的位置，把 prompt 部分的 label 设为 -100
        # 这种方法虽然简单，但对于固定的 template 比较有效
        prompt_ids = tokenizer(prompt, max_length=512, truncation=True)["input_ids"]
        # 去掉结尾可能多出的 eos token (因为 tokenize 单独句子时可能会加)
        if prompt_ids[-1] == tokenizer.eos_token_id:
            prompt_ids = prompt_ids[:-1]
            
        prompt_len = len(prompt_ids)
        
        # 将 output 部分的标签设为 input_ids
        if prompt_len < len(input_ids):
             labels[prompt_len:] = input_ids[prompt_len:]
             tokenized["labels"] = labels
        return tokenized

    tokenized_dataset = dataset.map(process_func, remove_columns=dataset.column_names)

    # --- 训练参数 ---
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4, # RTX 4060 8G 显存，batch 4 一般没问题
        gradient_accumulation_steps=4,
        logging_steps=10,
        num_train_epochs=3,
        save_steps=100,
        learning_rate=2e-4,
        save_on_each_node=True, # 注意：在单机训练中通常不需要此参数，不过保留也无妨
        fp16=True  # 使用混合精度
    )

    # --- Trainer ---
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )

    print("Starting training...")
    trainer.train()
    
    print(f"Training finished. Saving to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()
