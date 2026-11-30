# Qwen2.5-0.5B-Instruct SFT / LoRA / QLoRA 课堂演示

这个仓库配套课堂汇报《SFT 如何让模型遵循指令；LoRA、QLoRA 与量化的基本作用》。

演示任务：将校园反馈分类为三种自定义标签。

- `Q`：咨询
- `C`：投诉
- `P`：表扬

模型首先在一组“指令 + 标准回答”样本上执行 SFT；为了降低课堂设备的资源要求，更新方式采用 LoRA，而不是全参数微调。训练与验证数据完全分开，并记录逐 Epoch 损失。

仓库同时包含一套独立的 QLoRA 对照实验，在相同数据、LoRA 配置和随机种子下比较 FP32 LoRA 与 NF4 4-bit QLoRA。

## 文件

- `SFT_LoRA_Qwen2.5.ipynb`：完整 Jupyter Notebook，包含数据格式、标签遮罩、LoRA 配置、训练循环、损失曲线和前后对比。
- `train_sft_lora.py`：可复现同一流程的命令行脚本。
- `data/feedback_train.json`：18 条训练样本。
- `data/feedback_val.json`：6 条验证样本。
- `artifacts/sft_lora_qwen25/metrics.json`：本次运行的真实指标。
- `artifacts/sft_lora_qwen25/loss_curve.png`：训练与验证损失曲线。

## 本次运行结果

| Epoch | 训练损失 | 验证损失 |
|---:|---:|---:|
| 1 | 0.5669 | 0.4160 |
| 2 | 0.5242 | 0.3697 |
| 3 | 0.3815 | 0.2761 |

- 总参数：495,114,112
- LoRA 可训练参数：1,081,344（0.2184%）
- 验证集：6 条，准确率从 33.3% 到 100%
- 示例：`校园邮箱怎么开通` 的预测标签从 `P` 修正为 `Q`
- 本次 CUDA 运行耗时：约 7.85 秒（环境相关）

> 6 条验证样本只用于验证课堂演示流程，不用于证明通用能力。

## QLoRA 对照实验

完整交付位于 [`qlora_qwen25_demo/`](qlora_qwen25_demo/)：

- [Qwen2.5 QLoRA Notebook](qlora_qwen25_demo/Qwen2.5_QLoRA_Comparison.ipynb)
- [训练与验证曲线](qlora_qwen25_demo/assets/training_curves.png)
- [静态存储对比](qlora_qwen25_demo/assets/storage_comparison.png)
- [实验报告](qlora_qwen25_demo/EXPERIMENT_REPORT.md)
- [可复现训练代码](qlora_qwen25_demo/qlora_compare.py)

本次真实 CPU 参考实验使用 NF4 分块量化、双重量化和 LoRA rank 8：

| 方案 | 最终验证损失 | 最终准确率 | 静态基座存储 |
|---|---:|---:|---:|
| LoRA（FP32） | 0.2322 | 100.0% | 1888.7 MiB |
| QLoRA（NF4） | 0.6990 | 83.3% | 699.7 MiB |

QLoRA 将静态基座存储降低约 63%，但 6 条验证样本上的准确率下降 16.7 个百分点。由于 1 条样本差异就会造成该幅度变化，结果仅说明当前小样本配置下的可观察影响，不能据此判断 QLoRA 的普遍优劣。

![QLoRA 训练曲线](qlora_qwen25_demo/assets/training_curves.png)

![QLoRA 配置代码截图](qlora_qwen25_demo/assets/code_01_qlora_config.png)

### 训练与验证损失

![训练与验证损失曲线](artifacts/sft_lora_qwen25/loss_curve.png)

### Notebook 截图

![标签遮罩与输出](assets/notebook_mask_dark.png)

![训练循环与真实运行日志](assets/notebook_train_dark.png)

## 快速运行

```bash
python -m pip install -r requirements.txt
python train_sft_lora.py
```

默认从 Hugging Face 加载 `Qwen/Qwen2.5-0.5B-Instruct`。若模型已经下载到本地，可设置环境变量：

```bash
MODEL_PATH=/path/to/Qwen2.5-0.5B-Instruct python train_sft_lora.py
```

Windows PowerShell：

```powershell
$env:MODEL_PATH = "D:\models\Qwen2.5-0.5B-Instruct"
python train_sft_lora.py
```

没有 GPU 时脚本会自动使用 CPU。默认训练配置适合课堂演示；若用于正式任务，应扩大数据规模、进行任务级评测，并调小学习率或启用早停。

## 标记遮罩

提示词与模板 Token 的标签设为 `-100`，只在助手标签 `Q/C/P` 和结束 Token 上计算交叉熵。因此，SFT 学习的是“给定指令后应生成什么回答”，不是让模型重新生成用户问题。

## 说明

本演示只验证训练流程和损失变化，不证明一个很小的合成数据集能带来通用能力提升。正式指令微调还需要任务多样性、去重、防泄漏、人工抽检和独立测试集。
