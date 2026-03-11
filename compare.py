import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import sys

BASE_MODEL_PATH = r"d:\Transformer\qwen3-0.6B\Qwen\Qwen3-0___6B"
LORA_PATH = r"d:\Transformer\qwen3-0.6B\output_qwen_lora"

def generate_response(model, tokenizer, instruction, input_text):
    prompt = f"Instruction: {instruction}\nInput: {input_text}\nOutput: "
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=128, 
            do_sample=True, 
            temperature=0.7,
            top_p=0.9
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 提取 Output 后面的内容
    if "Output: " in response:
        response = response.split("Output: ")[1]
    return response.strip()

def main():
    print(f"Loading Base Model from {BASE_MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    # 显存够的话，可以 fp16 加载
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, 
        device_map="auto", 
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    # 这里的测试用例应该和你训练数据里的分布一致，但不要完全一样
    test_cases = [
        {
            "instruction": "请针对该疾病提供基础的生活方式指导。",
            "input": "脂肪肝" 
        },
        {
            "instruction": "患者出现某种症状，询问挂号科室。",
            "input": "我感觉头晕，想吐，应该去哪个科室？"
        }
    ]
    
    print("\n" + "="*50)
    print("Testing Base Model (Before Finetuning)")
    print("="*50)
    
    for case in test_cases:
        print(f"Input: {case['input']}")
        res = generate_response(base_model, tokenizer, case["instruction"], case["input"])
        print(f"Response: {res}\n")

    print("\n" + "="*50)
    print("Loading LoRA Adapter and Testing (After Finetuning)")
    print("="*50)
    
    try:
        lora_model = PeftModel.from_pretrained(base_model, LORA_PATH)
    except Exception as e:
        print(f"Error loading LoRA adapter: {e}")
        print("Please make sure you have finished training and the path is correct.")
        sys.exit(1)
        
    for case in test_cases:
        print(f"Input: {case['input']}")
        res = generate_response(lora_model, tokenizer, case["instruction"], case["input"])
        print(f"Response: {res}\n")

if __name__ == "__main__":
    main()
