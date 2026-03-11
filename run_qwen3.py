# -*- coding: utf-8 -*-
"""
这是一个用于加载和运行本地 Qwen3-0.6B 模型的示例脚本。

请先确保您已安装必要的库:
pip install transformers torch sentencepiece accelerate

然后直接运行此脚本:
python run_qwen3.py
"""
import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    """
    主函数，用于加载和运行模型。
    """
    # --- 1. 配置模型路径 ---
    # 使用 os.path.join 动态构建路径，使其更具可移植性
    # __file__ 代表当前脚本文件 (run_qwen3.py)
    # os.path.dirname(__file__) 获取脚本所在的目录
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "Qwen", "Qwen3-0___6B")
        
        # 检查模型路径是否存在
        if not os.path.isdir(model_path):
            print(f"错误：模型路径不存在: {model_path}")
            print("请确保 'Qwen/Qwen3-0___6B' 文件夹与此脚本位于同一目录下。")
            return

    except NameError:
        # 如果在交互式环境（如Jupyter）中运行，__file__ 可能未定义
        model_path = "Qwen/Qwen3-0___6B"
        if not os.path.isdir(model_path):
             print(f"错误：模型路径不存在: {model_path}")
             print("请确保您在 D:\\Transformer\\qwen3-0.6B 目录下运行此代码。")
             return


    # --- 2. 加载分词器和模型 ---
    print(f"正在从本地路径加载模型: {model_path}")
    
    try:
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",  # 自动分配到 GPU 或 CPU
            trust_remote_code=True
        )
    except Exception as e:
        print(f"加载模型或分词器时出错: {e}")
        print("请检查模型文件是否完整，以及是否已安装所有必需的库 (transformers, torch, sentencepiece, accelerate)。")
        return

    device = model.device
    print(f"模型已成功加载到设备: {device}")
    print("-" * 30)

    # --- 3. 准备对话输入 ---
    # Qwen模型使用特定的对话模板
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": " 请你使用python3编写一个两数之和的函数"}
    ]
    
    # 应用模板
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # --- 4. 模型推理 ---
    print("用户输入: 请你使用python3编写一个两数之和的函数")
    print("\n正在生成回复...")
    
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    # 使用 **model_inputs 将 input_ids 和 attention_mask 一起传入
    # 同时设置 pad_token_id 来消除警告
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # 从生成结果中移除输入部分
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    # --- 5. 解码并打印结果 ---
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print("\n模型的回复:")
    print("=" * 30)
    print(response.strip())
    print("=" * 30)


if __name__ == "__main__":
    main()
