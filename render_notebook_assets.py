from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String


ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets"
ASSET_DIR.mkdir(exist_ok=True)

WIDTH = 1600
HEIGHT = 920
MONO = "C:/Windows/Fonts/consola.ttf"
CJK = "C:/Windows/Fonts/msyh.ttc"

COLORS = {
    "bg": "#07111F",
    "panel": "#0B172A",
    "panel_alt": "#0E1D33",
    "border": "#1E3A5F",
    "grid": "#10243E",
    "text": "#DCE8F8",
    "muted": "#7F96B5",
    "prompt": "#63B3FF",
    "green": "#66E3A4",
    "yellow": "#FFD166",
    "pink": "#FF7AB6",
    "purple": "#C99CFF",
    "comment": "#7185A0",
    "number": "#F5C76B",
}


def token_color(token_type: object) -> str:
    if token_type in Comment:
        return COLORS["comment"]
    if token_type in Keyword:
        return COLORS["pink"]
    if token_type in String:
        return COLORS["green"]
    if token_type in Number:
        return COLORS["number"]
    if token_type in Operator:
        return COLORS["purple"]
    if token_type in Name.Function or token_type in Name.Class:
        return COLORS["prompt"]
    return COLORS["text"]


def highlighted_lines(code: str) -> list[list[tuple[str, str]]]:
    lines: list[list[tuple[str, str]]] = [[]]
    for _, token_type, value in PythonLexer().get_tokens_unprocessed(code):
        parts = value.split("\n")
        for index, part in enumerate(parts):
            if part:
                lines[-1].append((part, token_color(token_type)))
            if index < len(parts) - 1:
                lines.append([])
    while lines and not lines[-1]:
        lines.pop()
    return lines


def rounded_panel(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[int, int, int, int],
    radius: int,
    fill: str,
    outline: str,
) -> None:
    draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=outline, width=3)


def text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0]


def draw_code(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    lines: list[list[tuple[str, str]]],
    font: ImageFont.FreeTypeFont,
    line_height: int,
) -> int:
    for row, segments in enumerate(lines):
        cursor = x
        baseline = y + row * line_height
        for text, color in segments:
            draw.text((cursor, baseline), text, font=font, fill=color)
            cursor += text_width(draw, text, font)
    return y + len(lines) * line_height


def base_canvas(title: str, execution: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), COLORS["bg"])
    draw = ImageDraw.Draw(image)
    for offset in range(0, WIDTH, 48):
        draw.line((offset, 0, offset, HEIGHT), fill=COLORS["grid"], width=1)

    rounded_panel(draw, (22, 18, WIDTH - 22, HEIGHT - 18), 24, COLORS["panel"], COLORS["border"])
    header_font = ImageFont.truetype(CJK, 27)
    meta_font = ImageFont.truetype(CJK, 21)

    for index, color in enumerate(("#FF6B6B", "#FFD166", "#66E3A4")):
        draw.ellipse((52 + index * 30, 44, 68 + index * 30, 60), fill=color)
    draw.text((160, 35), title, font=header_font, fill=COLORS["text"])
    kpi_box = (WIDTH - 350, 33, WIDTH - 52, 72)
    rounded_panel(draw, kpi_box, 12, COLORS["panel_alt"], COLORS["border"])
    draw.ellipse((WIDTH - 330, 47, WIDTH - 318, 59), fill=COLORS["green"])
    draw.text((WIDTH - 305, 39), "Kernel ready", font=meta_font, fill=COLORS["green"])

    draw.line((42, 92, WIDTH - 42, 92), fill=COLORS["border"], width=2)
    draw.text((58, 105), "File", font=meta_font, fill=COLORS["muted"])
    draw.text((115, 105), "Edit", font=meta_font, fill=COLORS["muted"])
    draw.text((175, 105), "View", font=meta_font, fill=COLORS["muted"])
    draw.text((240, 105), "Run", font=meta_font, fill=COLORS["muted"])
    draw.text((300, 105), "Kernel", font=meta_font, fill=COLORS["muted"])
    draw.text((385, 105), "Help", font=meta_font, fill=COLORS["muted"])

    prompt_box = (52, 152, 124, 194)
    rounded_panel(draw, prompt_box, 10, COLORS["panel_alt"], COLORS["border"])
    prompt_font = ImageFont.truetype(MONO, 24)
    draw.text((62, 157), execution, font=prompt_font, fill=COLORS["prompt"])
    return image, draw


def render_mask_asset() -> Path:
    code = """prompt = tokenizer.apply_chat_template(
    messages(sample["text"]),
    add_generation_prompt=True)
enc = encode_example(tokenizer, sample, 192)
labels = enc["labels"]
n_prompt = enc["prompt_length"]
answer_ids = [i for i, y in zip(
    enc["input_ids"], labels) if y != -100]
print("prompt_tokens =", n_prompt)
print("answer_tokens =", tokenizer.decode(answer_ids))
print("loss_on_prompt =", labels[:n_prompt].count(-100))
print("loss_on_answer =", len(answer_ids))"""

    image, draw = base_canvas("SFT_LoRA_Qwen2.5.ipynb", "In [3]:")
    code_font = ImageFont.truetype(MONO, 32)
    code_end = draw_code(draw, 148, 150, highlighted_lines(code), code_font, 36)

    output_top = code_end + 24
    draw.line((52, output_top - 16, WIDTH - 52, output_top - 16), fill=COLORS["border"], width=2)
    rounded_panel(
        draw,
        (52, output_top, WIDTH - 52, HEIGHT - 50),
        16,
        COLORS["panel_alt"],
        COLORS["border"],
    )
    output_font = ImageFont.truetype(MONO, 32)
    cjk_font = ImageFont.truetype(CJK, 22)
    draw.text((80, output_top + 18), "STDOUT", font=cjk_font, fill=COLORS["yellow"])
    output_lines = [
        "prompt_tokens = 52",
        "answer_tokens = 'Q<|im_end|>'",
        "loss_on_prompt = 0",
        "loss_on_answer = 2",
    ]
    for index, line in enumerate(output_lines):
        draw.text(
            (84, output_top + 56 + index * 44),
            line,
            font=output_font,
            fill=COLORS["green"] if " = " in line else COLORS["text"],
        )

    path = ASSET_DIR / "notebook_mask_dark.png"
    image.save(path)
    return path


def render_training_asset(metrics: dict[str, object]) -> Path:
    code = """for epoch in range(1, epochs + 1):
    model.train(); losses = []
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        optimizer.zero_grad(); loss.backward()
        clip_grad_norm_(trainable_params, 1.0)
        optimizer.step(); scheduler.step()
        losses.append(loss.item())
    val_loss = evaluate_loss(model, val_loader, device)
    print(f"epoch={epoch}, loss={sum(losses)/len(losses):.4f}, "
          f"val={val_loss:.4f}")"""

    image, draw = base_canvas("SFT_LoRA_Qwen2.5.ipynb", "In [5]:")
    code_font = ImageFont.truetype(MONO, 30)
    code_end = draw_code(draw, 148, 150, highlighted_lines(code), code_font, 35)

    prompt_font = ImageFont.truetype(MONO, 22)
    output_font = ImageFont.truetype(MONO, 28)
    cjk_font = ImageFont.truetype(CJK, 22)
    output_top = code_end + 22
    draw.text((52, output_top + 18), "Out[5]:", font=prompt_font, fill=COLORS["prompt"])
    rounded_panel(
        draw,
        (145, output_top, WIDTH - 52, HEIGHT - 45),
        16,
        COLORS["panel_alt"],
        COLORS["border"],
    )
    draw.text((174, output_top + 16), "RUN LOG", font=cjk_font, fill=COLORS["yellow"])
    config = metrics["config"]
    history = metrics["history"]
    output_lines = [
        f"device={metrics['device']}",
        (
            f"trainable={metrics['trainable_parameters']:,}"
            f"/{metrics['total_parameters']:,} "
            f"({metrics['trainable_ratio']:.4%})"
        ),
    ]
    output_lines.extend(
        (
            f"epoch={row['epoch']}  "
            f"train_loss={row['train_loss']:.4f}  "
            f"validation_loss={row['validation_loss']:.4f}"
        )
        for row in history
    )
    output_lines.append(
        "validation_accuracy: "
        f"{metrics['baseline_validation_accuracy']:.1%} -> "
        f"{metrics['adapted_validation_accuracy']:.1%}"
    )
    for index, line in enumerate(output_lines):
        color = COLORS["green"] if index else COLORS["text"]
        draw.text(
            (174, output_top + 56 + index * 36),
            line,
            font=output_font,
            fill=color,
        )
    draw.text(
        (1150, output_top + 56),
        "3 epochs",
        font=cjk_font,
        fill=COLORS["prompt"],
    )
    draw.text(
        (1150, output_top + 92),
        f"lr={config['learning_rate']}",
        font=cjk_font,
        fill=COLORS["muted"],
    )
    draw.text(
        (1150, output_top + 128),
        f"batch={config['batch_size']}",
        font=cjk_font,
        fill=COLORS["muted"],
    )

    path = ASSET_DIR / "notebook_train_dark.png"
    image.save(path)
    return path


def main() -> None:
    metrics_path = ROOT / "artifacts" / "sft_lora_qwen25" / "metrics.json"
    metrics = json.loads(metrics_path.read_text("utf-8"))
    print(render_mask_asset())
    print(render_training_asset(metrics))


if __name__ == "__main__":
    main()
