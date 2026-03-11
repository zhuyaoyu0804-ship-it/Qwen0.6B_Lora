import json
import random

# --- 1. 准备素材库 (可以自己扩充) ---
diseases = ["高血压", "2型糖尿病", "慢性胃炎", "过敏性鼻炎", "偏头痛", "失眠症", "支气管哮喘", "脂肪肝"]
symptoms = ["头晕", "乏力", "恶心", "失眠", "关节痛", "咳嗽", "腹痛", "心悸"]
departments = ["心内科", "内分泌科", "消化内科", "耳鼻喉科", "神经内科", "呼吸内科"]

# 模板 1：疾病建议类
template_advice = [
    {
        "instruction": "请针对该疾病提供基础的生活方式指导。",
        "input_format": "{disease}",
        "output_format": "对于{disease}患者，建议遵循以下原则：\n1. 保持规律作息，避免过度劳累。\n2. 饮食清淡，避免辛辣刺激性食物。\n3. 定期监测身体指标，如有不适及时就医。\n4. 遵医嘱按时服药。"
    },
    {
        "instruction": "患者出现某种症状，询问挂号科室。",
        "input_format": "我感觉{symptom}已经持续一周了，应该去哪个科室？",
        "output_format": "如果主要症状是{symptom}，建议优先前往{department}进行检查。医生可能会开具血常规或影像学检查以明确病因。"
    }
]

# --- 2. 生成函数 ---
def generate_data(num_samples=1000):
    dataset = []
    
    for _ in range(num_samples):
        # 随机选择一个模板
        tmpl = random.choice(template_advice)
        
        # 随机选择填充词
        d = random.choice(diseases)
        s = random.choice(symptoms)
        dept = random.choice(departments)
        
        # 构建数据
        item = {
            "instruction": tmpl["instruction"],
            "input": tmpl["input_format"].format(disease=d, symptom=s),
            "output": tmpl["output_format"].format(disease=d, symptom=s, department=dept)
        }
        dataset.append(item)
    
    return dataset

# --- 3. 执行并保存 ---
if __name__ == "__main__":
    print("正在生成数据...")
    data = generate_data(1000)
    
    filename = "medical_finetune_data.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        
    print(f"✅ 成功生成 {len(data)} 条数据，已保存为 {lora_data}")
    print("现在你可以把这个文件放进 LLaMA-Factory 的 data 目录了！")