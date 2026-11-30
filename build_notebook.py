from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "SFT_LoRA_Qwen2.5.ipynb"


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip() + "\n")


def markdown(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


notebook = nbf.v4.new_notebook(
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    }
)

notebook.cells = [
    markdown(
        """
# SFT 如何让模型遵循指令

## 使用 Qwen2.5-0.5B-Instruct 进行 LoRA 指令微调

本 Notebook 使用 18 条训练样本和 6 条独立验证样本，演示以下流程：

1. 套用 Qwen 聊天模板；
2. 将用户指令位置的标签遮蔽为 `-100`；
3. 只在助手回答 Token 上计算交叉熵；
4. 使用 LoRA 训练；
5. 记录逐 Epoch 训练损失和验证损失；
6. 比较微调前后的验证集表现。

> 这是课堂流程演示，不代表小数据集足以训练通用模型。
"""
    ),
    code(
        """
import json
import os
from pathlib import Path

import torch
from IPython.display import Image, Markdown, display
from transformers import AutoTokenizer

from train_sft_lora import (
    RunConfig,
    SYSTEM_PROMPT,
    encode_example,
    messages,
    run,
)

MODEL_PATH = os.environ.get("MODEL_PATH", "Qwen/Qwen2.5-0.5B-Instruct")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Model: {MODEL_PATH}")
"""
    ),
    code(
        """
train_items = json.loads(Path("data/feedback_train.json").read_text("utf-8"))
val_items = json.loads(Path("data/feedback_val.json").read_text("utf-8"))

print(f"训练样本: {len(train_items)}")
print(f"验证样本: {len(val_items)}")
for item in train_items[:6]:
    print(f'{item["label"]}  {item["text"]}')
"""
    ),
    code(
        """
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
sample = train_items[0]
prompt = tokenizer.apply_chat_template(
    messages(sample["text"]),
    tokenize=False,
    add_generation_prompt=True,
)
encoded = encode_example(tokenizer, sample, max_length=192)
prompt_len = encoded["prompt_length"]
answer_ids = [token for token, label in zip(encoded["input_ids"], encoded["labels"]) if label != -100]

print(prompt)
print("-" * 72)
print(f"prompt_tokens={prompt_len}")
print(f"answer_tokens={tokenizer.decode(answer_ids)!r}")
print(f"loss_on_prompt={sum(label != -100 for label in encoded['labels'][:prompt_len])}")
print(f"loss_on_answer={sum(label != -100 for label in encoded['labels'][prompt_len:])}")
"""
    ),
    code(
        """
config = RunConfig()
print("LoRA 配置")
print(f"rank r        = {config.lora_r}")
print(f"lora_alpha    = {config.lora_alpha}")
print(f"dropout       = {config.lora_dropout}")
print("target_modules = q_proj, k_proj, v_proj, o_proj")
print()
print("SFT 目标：给定指令与正确前缀，提高标准回答 Token 的概率。")
print("LoRA 目标：冻结基座，只更新低秩 A/B 矩阵。")
"""
    ),
    markdown(
        """
## 开始训练

以下单元格会加载模型、执行 3 个 Epoch 的 LoRA-SFT，并在
`artifacts/sft_lora_qwen25/` 中保存适配器、指标和损失曲线。
"""
    ),
    code(
        """
from types import SimpleNamespace

run_args = SimpleNamespace(
    model_path=MODEL_PATH,
    data_dir="data",
    output_dir="artifacts/sft_lora_qwen25",
    epochs=3,
    batch_size=3,
    learning_rate=2e-4,
    seed=42,
)
result = run(run_args)
"""
    ),
    code(
        """
history_rows = "\\n".join(
    f'| {row["epoch"]} | {row["train_loss"]:.4f} | {row["validation_loss"]:.4f} |'
    for row in result["history"]
)
summary = f'''
### 本次运行

| 指标 | 结果 |
|---|---:|
| 总参数 | {result["total_parameters"]:,} |
| 可训练参数 | {result["trainable_parameters"]:,} |
| 可训练比例 | {result["trainable_ratio"]:.4%} |
| 验证准确率（微调前） | {result["baseline_validation_accuracy"]:.1%} |
| 验证准确率（微调后） | {result["adapted_validation_accuracy"]:.1%} |

| Epoch | 训练损失 | 验证损失 |
|---:|---:|---:|
{history_rows}
'''
display(Markdown(summary))
"""
    ),
    code(
        """
loss_curve = Path(result["loss_curve"])
display(Image(filename=str(loss_curve), width=900))
"""
    ),
    code(
        """
demo = result["demo"]
display(
    Markdown(
        f'''
### 微调前后对比

**输入：** {demo["text"]}

**期望标签：** `{demo["expected"]}`

| 阶段 | 模型预测 |
|---|---|
| 微调前 | `{demo["before"]}` |
| 微调后 | `{demo["after"]}` |

微调后的标签置信度：`{demo["after_confidence"]:.1%}`
'''
    )
)
"""
    ),
    markdown(
        """
## 进一步连接到 QLoRA

本机执行使用了 LoRA，因为 0.5B 模型可以直接放入显存。QLoRA 不改变上述 SFT 损失，
它改变的是冻结基座的存储方式：

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
)
```

此时：

```text
4-bit 冻结基座 + BF16 LoRA Adapter
                   ↑
            仅训练这一部分
```

QLoRA 省下的是冻结基座权重的显存；激活值、临时张量和 LoRA 优化器状态仍然需要空间。
"""
    ),
]

nbf.write(notebook, OUTPUT)
print(f"Wrote {OUTPUT}")
