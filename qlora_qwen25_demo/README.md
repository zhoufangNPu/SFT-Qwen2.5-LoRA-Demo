# Qwen2.5-0.5B-Instruct：LoRA 与 QLoRA 对照实验

本目录给出一个可运行的 QLoRA 教学示例，并在同一份数据、同一套 LoRA 超参数和同一个随机种子下，对照：

1. `LoRA`：BF16（GPU）或 FP32（本机 CPU）冻结基座 + FP32 LoRA Adapter；
2. `QLoRA`：NF4 4-bit 冻结基座 + FP32 LoRA Adapter。

演示任务为校园反馈三分类：`Q` 咨询、`C` 投诉、`P` 表扬。训练集 18 条，验证集 6 条，二者严格分离。

## 交付文件

- `Qwen2.5_QLoRA_Comparison.ipynb`：完整 Notebook，含原理说明、标签遮罩、NF4 配置、训练、评估与曲线。
- `qlora_compare.py`：Notebook 对应的可复现实验脚本。
- `artifacts/cpu_reference_20261130/`：本机真实 CPU 对照实验生成的指标、训练曲线和存储对比图。
- `assets/code_*.png`：Notebook 代码与运行输出的截图，可直接放入汇报材料。
- `assets/training_curves.png`、`assets/storage_comparison.png`：便于直接插入课件的曲线图副本。
- `EXPERIMENT_REPORT.md`：实验设计、结果解释和局限。

## 两条执行路径

### CUDA：标准 bitsandbytes QLoRA

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    model_source,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)
```

### CPU：纯 PyTorch NF4 参考实现

当前 Windows 主机无法初始化 NVIDIA 驱动，因此实际曲线使用 `NF4Linear`：

- 沿展平权重每 64 个元素分块；
- 每块按绝对最大值归一化，再映射到 QLoRA 的 16 级 NF4 码本；
- 两个 4-bit 索引压入一个 `uint8`；
- 块缩放因子再做 8-bit 双重量化；
- 前向时即时反量化冻结权重，仅训练 LoRA 的 A/B 矩阵。

该实现验证的是 NF4 量化与 LoRA 训练的数学流程，不等价于 bitsandbytes 的 CUDA kernel 性能。报告中的耗时因此只用于本机相对比较。

CPU 参考实验默认启用“反量化缓存”：先完成 NF4 打包和静态存储测量，再缓存量化后的冻结权重以缩短教学实验时间。该模式仍保留量化带来的权重误差，但不保留逐层在线反量化的耗时与内存优势。若要在 CPU 上观察在线反量化开销，传入 `--no-cpu-dequant-cache`。

## 运行

```powershell
python -m pip install -r requirements.txt
python qlora_compare.py --output-dir artifacts/latest
```

脚本优先使用同工作区的本地模型：

```text
..\projects\llm_finetuning_smu_20261129\model_cache\Qwen2.5-0.5B-Instruct
```

也可通过 `--model-path` 或环境变量 `MODEL_PATH` 指定 Hugging Face 模型 ID/本地目录。

## 指标说明

- `validation_loss`：只对助手标签 Token 计算的交叉熵；
- `validation_accuracy`：Q/C/P 三类留出集准确率；
- `base_storage_mib`：去重后的全部参数、量化码与反量化缩放缓冲区；
- `training_seconds`：不含模型加载；
- `reconstruction_relative_l2`：NF4 反量化权重相对原始线性层权重的全局 L2 误差。

小验证集只能验证流程与相对趋势，不能代表生产任务效果。正式实验至少应扩展到数百条独立测试样本，并重复多个随机种子。
