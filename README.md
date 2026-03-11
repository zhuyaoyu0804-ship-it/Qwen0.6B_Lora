# Qwen3-0.6B 医疗领域微调示例项目

本项目是一个完整的示例，展示了如何在本地环境使用大语言模型 **Qwen3-0.6B** 进行特定垂直领域（以医疗建议和挂号分诊为例）的指令微调（Instruction Tuning）。我们使用了 **PEFT / LoRA** 技术，使得微调可以在消费级显卡（例如 RTX 4060 8GB）上高效进行。

项目覆盖了全流程方案，包括数据集构造、基础大模型测试、LoRA 权重训练和微调前后的推理效果对比。

## 📂 目录结构与功能

*   **`run_qwen3.py`**：测试验证基础模型。加载本地 Qwen3 模型并应用其内置 Chat Template，测试模型对话原生能力。
*   **`generate.py`**：数据生成脚本。使用预先定义好的模板（如医疗建议类、挂号科室类），快速生成用于微调 JSON 格式的假造医疗对话数据集 (`medical_finetune_data.json`)。
*   **`finetune.py`**：核心微调脚本。使用 `transformers` 库结合 `peft` 的 LoRA 配置来训练模型，目标是 `q_proj` 和 `v_proj`，并且采用了混合精度 (`FP16`)，优化了显存占用。
*   **`compare.py`**：效果对比脚本。一键验证在同样指令下，未做微调的基础网络（Base Model）与加载了 LoRA 权重后的模型之间的生成差距与效果提升。

## 🛠⚙️ 环境依赖

请确保您的环境中具备 Python 3.8+ 并已安装好如下包：

```bash
pip install torch transformers peft datasets sentencepiece accelerate
```

*如果你有更高配置的显卡（RTX 30/40 以上），可以在 `finetune.py` 中取消对 `flash_attention_2` 的注释，以进一步加快训练速度。*

## 🚀 快速开始

### 1. 准备本地模型权重
请预先下载 **Qwen3-0.6B** 模型文件（可从 Hugging Face 或 ModelScope 获取），下载后将模型文件夹放置在与脚本同级的目录下，并命名为：
`Qwen/Qwen3-0___6B`

### 2. 运行基础模型 (可选)
体验没有经过微调的基础模型的回答表现。
```bash
python run_qwen3.py
```

### 3. 生成拟造的垂直数据
为了让模型掌握特定任务的能力，运行以下脚本生成 1000 条医疗相关情景数据：
```bash
python generate.py
```
*执行后将在本文件夹下生成 `medical_finetune_data.json` 文件。*

### 4. 启动 LoRA 微调
执行微调代码进行参数更新，对于 8GB 显存设备本配置跑起来毫无压力。
```bash
python finetune.py
```
*微调训练产生的 LoRA adapter 和相关配置自动存放在 `output_qwen_lora/` 目录下。*

### 5. 对比验证效果
微调结束后，直接运行验证脚本，程序会自动将微调后输出的回答对比原始模型的回答，从而直观体验大模型的风格和知识注入效果。
```bash
python compare.py
```

## 📝 技术说明

*   **目标模型**: Qwen3-0.6B
*   **训练方法**: LoRA 监督微调 (SFT)
*   **LoRA 配置**: \(r=8\), \(lora\_alpha=32\), `target_modules=["q_proj", "v_proj"]`
*   **Prompt 格式化策略**: 在 `finetune.py` 中自定义组装了简单的 `Instruction: {}\nInput: {}\nOutput: ` 格式。使用此模板在 `compare.py` 推理中能有效截断触发回复。

## 📌 提示
此仓库是一个极简参考级别的 Demo，仅供学习交流及个人实验大模型微调流程使用，其中的医疗数据为虚构生成，且模型极小，不具备真正的临床和医疗问诊参考价值。
