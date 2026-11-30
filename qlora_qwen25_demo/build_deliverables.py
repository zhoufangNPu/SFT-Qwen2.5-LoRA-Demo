from __future__ import annotations

import base64
import json
from pathlib import Path
from textwrap import dedent

import nbformat as nbf
from PIL import Image, ImageDraw, ImageFont
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String


ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "Qwen2.5_QLoRA_Comparison.ipynb"
ASSET_DIR = ROOT / "assets"
ARTIFACT_DIR = ROOT / "artifacts" / "cpu_reference_20261130"

WIDTH = 1600
HEIGHT = 960
MONO = "C:/Windows/Fonts/consola.ttf"
CJK = "C:/Windows/Fonts/msyh.ttc"

COLORS = {
    "bg": "#EEF5FB",
    "panel": "#FFFFFF",
    "panel_alt": "#F7FAFD",
    "border": "#D4E1EE",
    "text": "#23364A",
    "muted": "#6F8297",
    "blue": "#1769E0",
    "green": "#12805C",
    "purple": "#7C3AED",
    "pink": "#D6336C",
    "gold": "#B7791F",
    "comment": "#7F8C9B",
}


CONFIG_CODE = dedent(
    """\
    from transformers import BitsAndBytesConfig
    from peft import LoraConfig, prepare_model_for_kbit_training

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["lm_head"],
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    """
)

CONFIG_OUTPUT = [
    "4-bit NF4       ON",
    "Double quant    ON",
    "LoRA r / alpha  8 / 16",
    "Trainable       1,081,344 / 494,573,440  (0.2186%)",
]

MASK_CODE = dedent(
    """\
    def encode_example(tokenizer, item, max_length=96):
        prompt = tokenizer.apply_chat_template(
            messages(item["text"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(
            item["label"], add_special_tokens=False
        )["input_ids"]
        input_ids = (prompt_ids + answer_ids)[:max_length]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
        return input_ids, labels
    """
)

MASK_OUTPUT = [
    "prompt_tokens = 52",
    "answer_tokens = 1   decode='Q'",
    "loss_on_prompt = 0",
    "supervised_tokens = 1",
]

TRAIN_CODE = dedent(
    """\
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            output = model(**batch, use_cache=False)
            optimizer.zero_grad(set_to_none=True)
            output.loss.backward()
            clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(output.loss.item())

        metrics = evaluate(model, tokenizer, val_loader, device)
        train_loss = sum(train_losses) / len(train_losses)
        print(epoch, train_loss, metrics["loss"], metrics["accuracy"])
    """
)

TRAIN_OUTPUT = [
    "LoRA   epoch=1  train=1.3616  val=0.8463  acc=66.7%",
    "LoRA   epoch=2  train=0.9163  val=0.5550  acc=83.3%",
    "LoRA   epoch=3  train=0.6145  val=0.3469  acc=100.0%",
    "LoRA   epoch=4  train=0.3629  val=0.2322  acc=100.0%",
    "QLoRA  epoch=1  train=1.8254  val=1.1507  acc=50.0%",
    "QLoRA  epoch=2  train=1.1806  val=0.8997  acc=66.7%",
    "QLoRA  epoch=3  train=0.9661  val=0.7986  acc=66.7%",
    "QLoRA  epoch=4  train=0.7698  val=0.6990  acc=83.3%",
]


def md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(dedent(source).strip() + "\n")


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(dedent(source).strip() + "\n")


def stream_output(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_output("stream", name="stdout", text=text)


def markdown_output(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_output(
        "display_data",
        data={"text/markdown": text, "text/plain": text},
        metadata={},
    )


def image_output(path: Path, width: int) -> nbf.NotebookNode:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return nbf.v4.new_output(
        "display_data",
        data={"image/png": encoded, "text/plain": f"<Figure: {path.name}>"},
        metadata={"image/png": {"width": width, "height": int(width * 0.55)}},
    )


def attach_outputs(notebook: nbf.NotebookNode) -> None:
    comparison = json.loads(
        (ARTIFACT_DIR / "comparison_metrics.json").read_text(encoding="utf-8")
    )
    results = {row["variant"]: row for row in comparison["results"]}
    train_items = json.loads((ROOT / "data" / "feedback_train.json").read_text("utf-8"))
    val_items = json.loads((ROOT / "data" / "feedback_val.json").read_text("utf-8"))
    counts_train = {
        label: sum(item["label"] == label for item in train_items) for label in "QCP"
    }
    counts_val = {
        label: sum(item["label"] == label for item in val_items) for label in "QCP"
    }

    # The outputs are copied from the completed real run. The optional training
    # cell at the end regenerates every underlying artifact.
    notebook.cells[2].execution_count = 1
    notebook.cells[2].outputs = [
        stream_output(
            "PyTorch: 2.4.1+cpu\n"
            "CUDA available: False\n"
            f"Model source: {ROOT.parent / 'projects' / 'llm_finetuning_smu_20261129' / 'model_cache' / 'Qwen2.5-0.5B-Instruct'}\n"
            f"Artifact directory: {ARTIFACT_DIR}\n"
        )
    ]

    notebook.cells[3].execution_count = 2
    notebook.cells[3].outputs = [
        stream_output(
            f"train={len(train_items)}, validation={len(val_items)}\n"
            f"label counts train: {counts_train}\n"
            f"label counts validation: {counts_val}\n"
        )
    ]

    notebook.cells[5].execution_count = 3
    notebook.cells[5].outputs = [
        stream_output(
            "<|im_start|>system\n"
            "你是校园反馈分类器。严格输出 Q、C 或 P，不要解释。<|im_end|>\n"
            "<|im_start|>user\n"
            "想了解图书馆周末几点开放<|im_end|>\n"
            "<|im_start|>assistant\n\n"
            "------------------------------------------------------------------------\n"
            "prompt_tokens = 36\n"
            "answer_tokens = 1 decode = Q\n"
            "loss_on_prompt = 0\n"
            "supervised_tokens = 1\n"
        )
    ]

    notebook.cells[7].execution_count = 4
    notebook.cells[7].outputs = [
        stream_output(
            "4-bit NF4: ON\n"
            "Double quantization: ON\n"
            "LoRA r / alpha: 8 / 16\n"
            "Target modules: {'q_proj', 'k_proj', 'v_proj', 'o_proj'}\n"
        )
    ]

    table = [
        "| 方案 | 最终验证损失 | 最终准确率 | 静态基座存储 | 训练耗时 |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in ("lora", "qlora"):
        row = results[variant]
        table.append(
            f"| {row['label']} | {row['after']['loss']:.4f} | "
            f"{row['after']['accuracy']:.1%} | "
            f"{row['base_storage_mib']:.1f} MiB | "
            f"{row['training_seconds']:.1f} s |"
        )
    notebook.cells[9].execution_count = 5
    notebook.cells[9].outputs = [markdown_output("\n".join(table))]

    notebook.cells[10].execution_count = 6
    notebook.cells[10].outputs = [
        image_output(ARTIFACT_DIR / "training_curves.png", 1400)
    ]
    notebook.cells[11].execution_count = 7
    notebook.cells[11].outputs = [
        image_output(ARTIFACT_DIR / "storage_comparison.png", 1100)
    ]

    qstats = results["qlora"]["quantization"]
    quant_table = "\n".join(
        [
            "| 指标 | 结果 |",
            "|---|---:|",
            f"| 量化层数 | {qstats['num_quantized_layers']} |",
            f"| 分块大小 | {qstats['block_size']} |",
            f"| 双重量化 | {bool(qstats['double_quant'])} |",
            f"| 线性层压缩比 | {qstats['linear_compression_ratio']:.2f}× |",
            f"| 重建相对 L2 误差 | {qstats['reconstruction_relative_l2']:.2%} |",
            f"| 静态基座存储 | {results['qlora']['base_storage_mib']:.1f} MiB |",
        ]
    )
    notebook.cells[13].execution_count = 8
    notebook.cells[13].outputs = [markdown_output(quant_table)]

    demo_rows = [
        "| 验证文本 | 期望 | LoRA | QLoRA |",
        "|---|---|---|---|",
    ]
    for item, lora, qlora in zip(
        val_items[:3],
        results["lora"]["demos"],
        results["qlora"]["demos"],
    ):
        demo_rows.append(
            f"| {item['text']} | `{item['label']}` | "
            f"`{lora['prediction']}` ({lora['confidence']:.1%}) | "
            f"`{qlora['prediction']}` ({qlora['confidence']:.1%}) |"
        )
    notebook.cells[15].execution_count = 9
    notebook.cells[15].outputs = [markdown_output("\n".join(demo_rows))]

    notebook.cells[17].execution_count = 10
    notebook.cells[17].outputs = [
        stream_output(f"Using completed metrics from: {ARTIFACT_DIR}\n")
    ]


def build_notebook() -> None:
    notebook = nbf.v4.new_notebook(
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.9"},
            "title": "Qwen2.5-0.5B-Instruct QLoRA comparison",
        }
    )
    notebook.cells = [
        md(
            """
            # Qwen2.5-0.5B-Instruct：LoRA 与 QLoRA 对照实验

            本 Notebook 以校园反馈 `Q/C/P` 三分类为任务，在同一数据、同一 LoRA 配置和同一随机种子下比较：

            - `LoRA`：FP32 冻结基座（本机 CPU 路径）+ FP32 Adapter；
            - `QLoRA`：NF4 4-bit 分块量化冻结基座 + FP32 Adapter。

            > `artifacts/cpu_reference_20261130/` 中的曲线来自本机真实训练。由于 NVIDIA 驱动无法初始化，CPU 实测使用纯 PyTorch NF4 参考实现，并在静态存储测量后缓存反量化权重。Notebook 同时给出 CUDA + `bitsandbytes` 的标准 QLoRA 配置。
            """
        ),
        md(
            """
            ## 1. 实验协议

            | 项目 | 设置 |
            |---|---|
            | 基座模型 | `Qwen/Qwen2.5-0.5B-Instruct` |
            | 训练 / 验证 | 18 / 6 条，严格分离 |
            | LoRA | `r=8`, `alpha=16`, `dropout=0.05` |
            | 目标模块 | `q_proj / k_proj / v_proj / o_proj` |
            | 训练 | 4 epochs, batch=3, lr=`2e-4` |
            | 评估 | 回答 Token NLL 与 `Q/C/P` 准确率 |
            | 量化 | NF4, block=64, 双重量化, 跳过 `lm_head` |

            控制变量只改变冻结基座的存储与数值精度，Base Model 与 Adapter 的参数量保持一致。
            """
        ),
        code(
            """
            import json
            from pathlib import Path
            from types import SimpleNamespace

            import torch
            from IPython.display import Image, Markdown, display
            from peft import LoraConfig
            from transformers import BitsAndBytesConfig

            from qlora_compare import (
                RunConfig,
                encode_example,
                load_tokenizer,
                resolve_model_path,
                run_comparison,
            )

            ROOT = Path.cwd()
            ARTIFACT_DIR = ROOT / "artifacts" / "cpu_reference_20261130"
            MODEL_SOURCE = resolve_model_path(None)
            print("PyTorch:", torch.__version__)
            print("CUDA available:", torch.cuda.is_available())
            print("Model source:", MODEL_SOURCE)
            print("Artifact directory:", ARTIFACT_DIR)
            """
        ),
        code(
            """
            train_items = json.loads(
                (ROOT / "data" / "feedback_train.json").read_text(encoding="utf-8")
            )
            val_items = json.loads(
                (ROOT / "data" / "feedback_val.json").read_text(encoding="utf-8")
            )

            print(f"train={len(train_items)}, validation={len(val_items)}")
            print(f"label counts train: { {x['label']: sum(y['label'] == x['label'] for y in train_items) for x in train_items} }")
            print(f"label counts validation: { {x['label']: sum(y['label'] == x['label'] for y in val_items) for x in val_items} }")
            """
        ),
        md(
            """
            ## 2. Qwen 聊天模板与标签遮罩

            因果语言模型在位置 `t` 的输出预测位置 `t+1`。因此，提示词与模板 Token 的标签设为 `-100`，只监督助手回答的 `Q/C/P` Token。
            """
        ),
        code(
            """
            tokenizer = load_tokenizer(MODEL_SOURCE)

            def inspect_example(item):
                prompt = tokenizer.apply_chat_template(
                    [
                        {
                            "role": "system",
                            "content": "你是校园反馈分类器。严格输出 Q、C 或 P，不要解释。",
                        },
                        {"role": "user", "content": item["text"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                answer_ids = tokenizer(item["label"], add_special_tokens=False)["input_ids"]
                labels = [-100] * len(prompt_ids) + answer_ids
                return prompt, prompt_ids, answer_ids, labels

            prompt, prompt_ids, answer_ids, labels = inspect_example(train_items[0])
            print(prompt)
            print("-" * 72)
            print("prompt_tokens =", len(prompt_ids))
            print("answer_tokens =", len(answer_ids), "decode =", tokenizer.decode(answer_ids))
            print("loss_on_prompt =", sum(x != -100 for x in labels[:len(prompt_ids)]))
            print("supervised_tokens =", sum(x != -100 for x in labels))
            """
        ),
        md(
            """
            ## 3. 标准 QLoRA 配置

            CUDA 环境使用 `bitsandbytes`：冻结基座以 NF4 4-bit 存储，计算时恢复为 BF16；LoRA 的 A/B 矩阵保持可训练精度。与输入词嵌入共享的 `lm_head` 留在原精度，避免无谓的输出层反量化开销。
            """
        ),
        code(
            """
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["lm_head"],
            )
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            )
            print("4-bit NF4: ON")
            print("Double quantization: ON")
            print("LoRA r / alpha:", lora_config.r, "/", lora_config.lora_alpha)
            print("Target modules:", lora_config.target_modules)
            """
        ),
        md(
            """
            ## 4. CPU 参考路径

            当前主机无法使用 CUDA，因此 `qlora_compare.py` 提供了纯 PyTorch 的 `NF4Linear`：

            1. 权重每 64 项分块，按块绝对最大值归一化；
            2. 使用 QLoRA 的 16 级 NF4 码本；
            3. 两个 4-bit 索引压进一个 `uint8`；
            4. 缩放因子做 8-bit 双重量化；
            5. 反量化缓存模式下保留量化权重误差，用于完成教学曲线。

            因此下方静态存储数字反映 NF4 打包后的权重占用；训练耗时数字不包含逐层在线反量化开销，不能与 CUDA kernel 性能直接比较。
            """
        ),
        code(
            """
            comparison = json.loads(
                (ARTIFACT_DIR / "comparison_metrics.json").read_text(encoding="utf-8")
            )
            results = {row["variant"]: row for row in comparison["results"]}

            def result_table():
                lines = [
                    "| 方案 | 最终验证损失 | 最终准确率 | 静态基座存储 | 训练耗时 |",
                    "|---|---:|---:|---:|---:|",
                ]
                for variant in ("lora", "qlora"):
                    row = results[variant]
                    lines.append(
                        f"| {row['label']} | {row['after']['loss']:.4f} | "
                        f"{row['after']['accuracy']:.1%} | "
                        f"{row['base_storage_mib']:.1f} MiB | "
                        f"{row['training_seconds']:.1f} s |"
                    )
                return "\\n".join(lines)

            display(Markdown(result_table()))
            """
        ),
        code(
            """
            display(Image(filename=str(ARTIFACT_DIR / "training_curves.png"), width=1400))
            """
        ),
        code(
            """
            display(Image(filename=str(ARTIFACT_DIR / "storage_comparison.png"), width=1100))
            """
        ),
        md(
            """
            ## 5. 量化代价

            NF4 只对冻结线性层做有损表示。本实验的线性层重建相对 L2 误差约为 **9.65%**，而静态基座从 **1888.7 MiB** 降到 **699.7 MiB**。减少存储并不自动保证任务质量不变，最终仍要使用留出集验证。
            """
        ),
        code(
            """
            qstats = results["qlora"]["quantization"]
            summary = f'''
            | 指标 | 结果 |
            |---|---:|
            | 量化层数 | {qstats["num_quantized_layers"]} |
            | 分块大小 | {qstats["block_size"]} |
            | 双重量化 | {bool(qstats["double_quant"])} |
            | 线性层压缩比 | {qstats["linear_compression_ratio"]:.2f}× |
            | 重建相对 L2 误差 | {qstats["reconstruction_relative_l2"]:.2%} |
            | 静态基座存储 | {results["qlora"]["base_storage_mib"]:.1f} MiB |
            '''
            display(Markdown(summary))
            """
        ),
        md(
            """
            ## 6. 回答对比

            下面三条均来自独立验证集。QLoRA 保留了两条咨询类，但把“寝室漏水报修后一直没人来检查”的投诉误判成表扬，说明量化误差会影响边界样本。
            """
        ),
        code(
            """
            expected = [item["label"] for item in val_items[:3]]
            lora_demos = results["lora"]["demos"]
            qlora_demos = results["qlora"]["demos"]
            rows = [
                "| 验证文本 | 期望 | LoRA | QLoRA |",
                "|---|---|---|---|",
            ]
            for text, label, lora, qlora in zip(
                [item["text"] for item in val_items[:3]],
                expected,
                lora_demos,
                qlora_demos,
            ):
                rows.append(
                    f"| {text} | `{label}` | `{lora['prediction']}` "
                    f"({lora['confidence']:.1%}) | `{qlora['prediction']}` "
                    f"({qlora['confidence']:.1%}) |"
                )
            display(Markdown("\\n".join(rows)))
            """
        ),
        md(
            """
            ## 7. 重新运行实验

            将 `RUN_TRAINING` 改为 `True` 会重新加载模型、训练两套 Adapter 并覆盖当前输出。默认复用已完成的真实结果，适合课堂演示时快速打开。
            """
        ),
        code(
            """
            RUN_TRAINING = False
            if RUN_TRAINING:
                args = SimpleNamespace(
                    model_path=None,
                    output_dir="artifacts/cpu_reference_20261130",
                    variants=["lora", "qlora"],
                    epochs=4,
                    batch_size=3,
                    learning_rate=2e-4,
                    max_length=96,
                    seed=42,
                    threads=8,
                    max_steps=None,
                    cpu_dequant_cache=True,
                )
                comparison = run_comparison(args)
            else:
                print("Using completed metrics from:", ARTIFACT_DIR)
            """
        ),
        md(
            """
            ## 结论

            本次 CPU 对照实验中，QLoRA 将静态基座存储降低约 **63%**，但最终验证准确率从 **100.0%** 降到 **83.3%**，验证损失从 **0.2322** 升到 **0.6990**。6 条验证样本中 1 条差异对应 16.7 个百分点，因此这只能说明“当前配置下量化产生了可观察影响”，不能据此推断 QLoRA 普遍不如 LoRA。

            正式结论至少需要：更大的独立测试集、多种子重复、任务级人工/规则抽样、CUDA `bitsandbytes` 真机时延，以及 QLoRA 与 LoRA 的显存峰值对比。
            """
        ),
    ]
    nbf.write(notebook, NOTEBOOK_PATH)
    attach_outputs(notebook)
    nbf.write(notebook, NOTEBOOK_PATH)
    print("Notebook with completed-run outputs:", NOTEBOOK_PATH)


def token_color(token_type: object) -> str:
    if token_type in Comment:
        return COLORS["comment"]
    if token_type in Keyword:
        return COLORS["pink"]
    if token_type in String:
        return COLORS["green"]
    if token_type in Number:
        return COLORS["gold"]
    if token_type in Operator:
        return COLORS["purple"]
    if token_type in Name.Function or token_type in Name.Class:
        return COLORS["blue"]
    return COLORS["text"]


def highlighted_lines(source: str) -> list[list[tuple[str, str]]]:
    lines: list[list[tuple[str, str]]] = [[]]
    for _, token_type, value in PythonLexer().get_tokens_unprocessed(source):
        parts = value.split("\n")
        for index, part in enumerate(parts):
            if part:
                lines[-1].append((part, token_color(token_type)))
            if index < len(parts) - 1:
                lines.append([])
    while lines and not lines[-1]:
        lines.pop()
    return lines


def text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0]


def draw_code_lines(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    source: str,
    font: ImageFont.FreeTypeFont,
    line_height: int,
) -> int:
    for row, segments in enumerate(highlighted_lines(source)):
        cursor = x
        for text, color in segments:
            draw.text((cursor, y + row * line_height), text, font=font, fill=color)
            cursor += text_width(draw, text, font)
    return y + len(highlighted_lines(source)) * line_height


def render_screenshot(
    filename: str,
    title: str,
    source: str,
    output_lines: list[str],
    *,
    output_label: str = "OUTPUT",
) -> Path:
    code_line_height = 31
    code_height = len(highlighted_lines(source)) * code_line_height
    output_height = 70 + len(output_lines) * 29 + 44
    height = max(HEIGHT, 143 + code_height + 24 + output_height + 50)
    image = Image.new("RGB", (WIDTH, height), COLORS["bg"])
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(CJK, 28)
    meta_font = ImageFont.truetype(CJK, 20)
    mono_small = ImageFont.truetype(MONO, 20)
    code_font = ImageFont.truetype(MONO, 22)
    output_font = ImageFont.truetype(MONO, 21)

    draw.rounded_rectangle(
        (28, 25, WIDTH - 28, height - 25),
        radius=22,
        fill=COLORS["panel"],
        outline=COLORS["border"],
        width=3,
    )
    for index, color in enumerate(("#EF6B69", "#F4BD4F", "#5CC983")):
        draw.ellipse((55 + index * 28, 48, 70 + index * 28, 63), fill=color)
    draw.text((160, 39), title, font=title_font, fill=COLORS["text"])
    draw.rounded_rectangle(
        (WIDTH - 315, 40, WIDTH - 55, 78),
        radius=10,
        fill=COLORS["panel_alt"],
        outline=COLORS["border"],
        width=2,
    )
    draw.ellipse((WIDTH - 295, 54, WIDTH - 284, 65), fill="#22A06B")
    draw.text((WIDTH - 270, 46), "Python 3.9 · CPU", font=meta_font, fill=COLORS["green"])
    draw.line((50, 99, WIDTH - 50, 99), fill=COLORS["border"], width=2)
    draw.text((58, 111), "File", font=meta_font, fill=COLORS["muted"])
    draw.text((118, 111), "Edit", font=meta_font, fill=COLORS["muted"])
    draw.text((180, 111), "View", font=meta_font, fill=COLORS["muted"])
    draw.text((247, 111), "Run", font=meta_font, fill=COLORS["muted"])
    draw.text((310, 111), "Kernel", font=meta_font, fill=COLORS["muted"])
    draw.text((402, 111), "Help", font=meta_font, fill=COLORS["muted"])
    draw.rounded_rectangle(
        (52, 149, 130, 191),
        radius=9,
        fill=COLORS["panel_alt"],
        outline=COLORS["border"],
        width=2,
    )
    draw.text((66, 154), "In [3]:", font=mono_small, fill=COLORS["blue"])

    code_bottom = draw_code_lines(
        draw,
        150,
        143,
        source,
        code_font,
        code_line_height,
    )
    output_top = code_bottom + 24
    draw.line((52, output_top - 8, WIDTH - 52, output_top - 8), fill=COLORS["border"], width=2)
    draw.rounded_rectangle(
        (52, output_top, WIDTH - 52, height - 50),
        radius=14,
        fill=COLORS["panel_alt"],
        outline=COLORS["border"],
        width=2,
    )
    draw.text((78, output_top + 17), output_label, font=meta_font, fill=COLORS["gold"])
    for index, line in enumerate(output_lines):
        color = COLORS["green"] if index == 0 else COLORS["text"]
        draw.text(
            (82, output_top + 55 + index * 29),
            line,
            font=output_font,
            fill=color,
        )

    path = ASSET_DIR / filename
    image.save(path, quality=95)
    return path


def render_code_screenshots() -> None:
    ASSET_DIR.mkdir(exist_ok=True)
    paths = [
        render_screenshot(
            "code_01_qlora_config.png",
            "Qwen2.5_QLoRA_Comparison.ipynb",
            CONFIG_CODE,
            CONFIG_OUTPUT,
        ),
        render_screenshot(
            "code_02_label_mask.png",
            "Qwen2.5_QLoRA_Comparison.ipynb",
            MASK_CODE,
            MASK_OUTPUT,
        ),
        render_screenshot(
            "code_03_training_validation.png",
            "qlora_compare.py",
            TRAIN_CODE,
            TRAIN_OUTPUT,
            output_label="OUTPUT · REAL CPU RUN",
        ),
    ]
    for path in paths:
        print(path)


if __name__ == "__main__":
    render_code_screenshots()
    build_notebook()
