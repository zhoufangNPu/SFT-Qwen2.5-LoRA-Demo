from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = (
    "你是校园反馈分类器。严格按照 Q=咨询、C=投诉、P=表扬 "
    "输出一个字母，不要解释。"
)
LABELS = ("Q", "C", "P")
ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "sft_lora_qwen25"


@dataclass
class RunConfig:
    seed: int = 42
    max_length: int = 192
    epochs: int = 3
    batch_size: int = 3
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05


class FeedbackDataset(Dataset[dict[str, str]]):
    def __init__(self, path: Path) -> None:
        self.items = json.loads(path.read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, str]:
        return self.items[index]


def messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"请判断以下校园反馈的类别：{text}"},
    ]


def encode_example(
    tokenizer: PreTrainedTokenizerBase,
    item: dict[str, str],
    max_length: int,
) -> dict[str, list[int]]:
    prompt = tokenizer.apply_chat_template(
        messages(item["text"]),
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_text = item["label"] + tokenizer.eos_token
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "prompt_length": len(prompt_ids),
    }


def collate_batch(
    features: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    max_len = max(len(item["input_ids"]) for item in features)

    def pad(values: list[int], value: int) -> list[int]:
        return values + [value] * (max_len - len(values))

    return {
        "input_ids": torch.tensor(
            [pad(item["input_ids"], pad_token_id) for item in features],
            dtype=torch.long,
        ),
        "attention_mask": torch.tensor(
            [pad(item["attention_mask"], 0) for item in features],
            dtype=torch.long,
        ),
        "labels": torch.tensor(
            [pad(item["labels"], -100) for item in features],
            dtype=torch.long,
        ),
    }


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_path: str, device: torch.device) -> tuple[Any, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.to(device)
    return model, tokenizer


def attach_lora(model: Any, config: RunConfig) -> Any:
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    model.print_trainable_parameters()
    return model


@torch.no_grad()
def evaluate_loss(
    model: Any,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch)
        response_tokens = int((batch["labels"] != -100).sum().item())
        total_loss += float(output.loss.item()) * response_tokens
        total_tokens += response_tokens
    return total_loss / max(total_tokens, 1)


def prompt_inputs(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    prompt = tokenizer.apply_chat_template(
        messages(text),
        tokenize=False,
        add_generation_prompt=True,
    )
    return {
        key: value.to(device)
        for key, value in tokenizer(prompt, return_tensors="pt").items()
    }


@torch.no_grad()
def predict_labels(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    items: list[dict[str, str]],
    device: torch.device,
) -> list[dict[str, float | str]]:
    model.eval()
    label_ids = {label: tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS}
    predictions: list[dict[str, float | str]] = []
    for item in items:
        inputs = prompt_inputs(tokenizer, item["text"], device)
        logits = model(**inputs).logits[0, -1]
        label_logits = torch.tensor(
            [float(logits[label_ids[label]]) for label in LABELS],
            device=logits.device,
        )
        probabilities = torch.softmax(label_logits, dim=0)
        best_index = int(torch.argmax(probabilities).item())
        prediction = LABELS[best_index]
        predictions.append(
            {
                "text": item["text"],
                "expected": item["label"],
                "prediction": prediction,
                "confidence": float(probabilities[best_index].item()),
            }
        )
    return predictions


def accuracy(predictions: list[dict[str, float | str]]) -> float:
    correct = sum(
        int(prediction["prediction"] == prediction["expected"])
        for prediction in predictions
    )
    return correct / len(predictions)


def plot_losses(
    epochs: list[int],
    train_losses: list[float],
    val_losses: list[float],
    output_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(
        epochs,
        train_losses,
        color="#1769E0",
        marker="o",
        linewidth=3.0,
        markersize=7,
        label="训练损失",
    )
    ax.plot(
        epochs,
        val_losses,
        color="#F59E0B",
        marker="s",
        linewidth=2.6,
        markersize=6,
        label="验证损失",
    )
    ax.fill_between(epochs, train_losses, color="#1769E0", alpha=0.08)
    ax.grid(axis="y", color="#D8E3F2", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9FB1C9")
    ax.tick_params(colors="#42526B", labelsize=11)
    ax.set_xlabel("训练轮次 Epoch", color="#42526B", fontsize=12)
    ax.set_ylabel("回答 Token 的交叉熵损失", color="#42526B", fontsize=12)
    ax.set_xticks(epochs)
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))

    run_config = RunConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT_DIR / data_dir
    train_items = json.loads((data_dir / "feedback_train.json").read_text("utf-8"))
    val_items = json.loads((data_dir / "feedback_val.json").read_text("utf-8"))

    device = choose_device()
    model_path = args.model_path or os.environ.get("MODEL_PATH") or MODEL_ID
    print(f"device={device}")
    print(f"model_source={model_path}")
    model, tokenizer = load_model(model_path, device)

    before_predictions = predict_labels(model, tokenizer, val_items, device)
    before_accuracy = accuracy(before_predictions)

    model = attach_lora(model, run_config)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    encoded_train = [
        encode_example(tokenizer, item, run_config.max_length) for item in train_items
    ]
    encoded_val = [
        encode_example(tokenizer, item, run_config.max_length) for item in val_items
    ]
    pad_token_id = int(tokenizer.pad_token_id)

    train_loader = DataLoader(
        encoded_train,
        batch_size=run_config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(run_config.seed),
        collate_fn=lambda batch: collate_batch(batch, pad_token_id),
    )
    val_loader = DataLoader(
        encoded_val,
        batch_size=run_config.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, pad_token_id),
    )

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=run_config.learning_rate,
        weight_decay=run_config.weight_decay,
    )
    steps_per_epoch = len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, steps_per_epoch // 2),
        num_training_steps=steps_per_epoch * run_config.epochs,
    )

    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for epoch in range(1, run_config.epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, run_config.grad_clip)
            optimizer.step()
            scheduler.step()
            batch_losses.append(float(loss.item()))

        validation_loss = evaluate_loss(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": sum(batch_losses) / len(batch_losses),
            "validation_loss": validation_loss,
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.4f} "
            f"validation_loss={validation_loss:.4f}"
        )

    elapsed_seconds = time.perf_counter() - started
    after_predictions = predict_labels(model, tokenizer, val_items, device)
    after_accuracy = accuracy(after_predictions)
    demo_index = next(
        (
            index
            for index, (before, after) in enumerate(
                zip(before_predictions, after_predictions)
            )
            if before["prediction"] != before["expected"]
            and after["prediction"] == after["expected"]
        ),
        0,
    )

    adapter_dir = output_dir / "lora_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    epochs = [int(row["epoch"]) for row in history]
    train_losses = [float(row["train_loss"]) for row in history]
    val_losses = [float(row["validation_loss"]) for row in history]
    loss_curve_path = output_dir / "loss_curve.png"
    plot_losses(epochs, train_losses, val_losses, loss_curve_path)

    result = {
        "model_id": MODEL_ID,
        "model_source": model_path,
        "device": str(device),
        "config": asdict(run_config),
        "train_samples": len(train_items),
        "validation_samples": len(val_items),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_ratio": trainable_params / total_params,
        "optimizer_steps": steps_per_epoch * run_config.epochs,
        "elapsed_seconds": elapsed_seconds,
        "history": history,
        "baseline_validation_accuracy": before_accuracy,
        "adapted_validation_accuracy": after_accuracy,
        "baseline_predictions": before_predictions,
        "adapted_predictions": after_predictions,
        "demo": {
            "text": val_items[demo_index]["text"],
            "expected": val_items[demo_index]["label"],
            "before": before_predictions[demo_index]["prediction"],
            "after": after_predictions[demo_index]["prediction"],
            "after_confidence": after_predictions[demo_index]["confidence"],
        },
        "loss_curve": str(loss_curve_path.relative_to(ROOT_DIR)),
        "adapter_dir": str(adapter_dir.relative_to(ROOT_DIR)),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"trainable_parameters={trainable_params:,}/{total_params:,} "
          f"({trainable_params / total_params:.4%})")
    print("history=" + json.dumps(history, ensure_ascii=False))
    print(
        f"validation_accuracy: {before_accuracy:.1%} -> {after_accuracy:.1%}"
    )
    print(
        "demo: "
        f"{result['demo']['text']} | "
        f"{result['demo']['before']} -> {result['demo']['after']} "
        f"(expected {result['demo']['expected']})"
    )
    print(f"metrics={output_dir / 'metrics.json'}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen2.5 SFT + LoRA classroom demo")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
