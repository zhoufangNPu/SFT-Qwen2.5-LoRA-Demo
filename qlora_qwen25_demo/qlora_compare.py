from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

# Some Windows Anaconda installations ship both Intel and LLVM OpenMP runtimes.
# Set the compatibility switch before importing PyTorch. It is only a local
# runtime workaround; Linux/CUDA training does not need it.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import psutil
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LOCAL_MODEL_PATH = (
    WORKSPACE
    / "projects"
    / "llm_finetuning_smu_20261129"
    / "model_cache"
    / "Qwen2.5-0.5B-Instruct"
)
SYSTEM_PROMPT = (
    "你是校园反馈分类器。严格按照 Q=咨询、C=投诉、P=表扬 "
    "输出一个字母，不要解释。"
)
LABELS = ("Q", "C", "P")

# The 16 normal-float values used by the QLoRA paper's NF4 data type.
NF4_LEVELS = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)
NF4_BOUNDARIES = (NF4_LEVELS[:-1] + NF4_LEVELS[1:]) / 2


@dataclass
class RunConfig:
    seed: int = 42
    epochs: int = 4
    batch_size: int = 2
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    max_length: int = 96
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    nf4_block_size: int = 64
    nf4_double_quant: bool = True


class FeedbackDataset(Dataset[dict[str, str]]):
    def __init__(self, path: Path) -> None:
        self.items = json.loads(path.read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, str]:
        return self.items[index]


def resolve_model_path(model_path: str | None) -> str:
    if model_path:
        return model_path
    if LOCAL_MODEL_PATH.exists():
        return str(LOCAL_MODEL_PATH)
    return os.environ.get("MODEL_PATH", MODEL_ID)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def has_bitsandbytes() -> bool:
    return importlib.util.find_spec("bitsandbytes") is not None


def messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"请判断以下校园反馈的类别：{text}"},
    ]


def encode_example(
    tokenizer: Any,
    item: dict[str, str],
    max_length: int,
) -> dict[str, list[int]]:
    prompt = tokenizer.apply_chat_template(
        messages(item["text"]),
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(item["label"], add_special_tokens=False)["input_ids"]
    if len(answer_ids) != 1:
        raise ValueError(
            f"Expected a single label token for {item['label']!r}, got {answer_ids}."
        )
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


def _unique_tensor_storage_bytes(model: nn.Module) -> int:
    seen: set[tuple[str, int]] = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            continue
        key = (str(tensor.device), tensor.data_ptr())
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    return total


class NF4Linear(nn.Module):
    """A small CPU-friendly reference implementation of a 4-bit NF4 linear.

    Production QLoRA uses bitsandbytes CUDA kernels. This module performs the
    same mathematical idea in pure PyTorch: block-wise 4-bit NF4 quantization,
    optional 8-bit double quantization of scales, and dequantization for the
    frozen base layer's forward pass.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: torch.Tensor | None,
        *,
        block_size: int,
        double_quant: bool,
    ) -> None:
        super().__init__()
        if block_size % 2:
            raise ValueError("NF4 block_size must be even for nibble packing.")
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.double_quant = double_quant
        self.register_buffer("qweight", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("qscales", torch.empty(0, dtype=torch.int8), persistent=False)
        self.register_buffer(
            "dequantized_weight",
            torch.empty(0, dtype=torch.float32),
            persistent=False,
        )
        self.scale_step = 0.0
        self._original_numel = 0
        self.reconstruction_relative_l2 = 0.0
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        block_size: int,
        double_quant: bool,
    ) -> "NF4Linear":
        module = cls(
            linear.in_features,
            linear.out_features,
            linear.bias,
            block_size=block_size,
            double_quant=double_quant,
        )
        module.quantize(linear.weight.detach())
        return module

    @torch.no_grad()
    def quantize(self, weight: torch.Tensor) -> None:
        flat = weight.detach().reshape(-1).to(device="cpu", dtype=torch.float32)
        self._original_numel = flat.numel()
        padded_numel = math.ceil(flat.numel() / self.block_size) * self.block_size
        padded = F.pad(flat, (0, padded_numel - flat.numel()))
        blocks = padded.reshape(-1, self.block_size)

        scales = blocks.abs().amax(dim=1)
        safe_scales = torch.where(scales > 0, scales, torch.ones_like(scales))
        if self.double_quant:
            scale_absmax = scales.abs().amax().clamp_min(1e-8)
            self.scale_step = float((scale_absmax / 127.0).item())
            qscales = torch.round(scales / self.scale_step).clamp(-127, 127).to(torch.int8)
            dequant_scales = qscales.to(torch.float32) * self.scale_step
        else:
            self.scale_step = 1.0
            dequant_scales = scales
            qscales = scales.to(torch.float16)

        # The output head has 136M weights. Expanding it to [blocks, 64, 16]
        # would transiently require ~8.7 GiB. Quantize block chunks instead,
        # matching the streaming spirit of bitsandbytes' kernels.
        packed_chunks: list[torch.Tensor] = []
        error_numerator = torch.zeros((), dtype=torch.float32)
        error_denominator = torch.zeros((), dtype=torch.float32)
        block_chunk_size = 32_768
        for start in range(0, blocks.shape[0], block_chunk_size):
            stop = min(start + block_chunk_size, blocks.shape[0])
            block_chunk = blocks[start:stop]
            scale_chunk = safe_scales[start:stop]
            normalized = block_chunk / scale_chunk[:, None]
            # NF4 levels are sorted, so 15 midpoint boundaries are equivalent
            # to argmin over all 16 distances, without materializing an 8.7 GiB
            # [num_weights, 16] distance tensor for the output head.
            codes = torch.bucketize(
                normalized.contiguous(),
                NF4_BOUNDARIES,
            ).to(torch.int64)
            low = codes[:, 0::2]
            high = codes[:, 1::2]
            packed_chunks.append((low | (high << 4)).to(torch.uint8))

            reconstructed = (
                NF4_LEVELS[codes] * dequant_scales[start:stop, None]
            )
            error_numerator += (block_chunk - reconstructed).pow(2).sum()
            error_denominator += block_chunk.pow(2).sum()

        packed = torch.cat(packed_chunks, dim=0)
        error_denominator = error_denominator.clamp_min(1e-12)
        self.reconstruction_relative_l2 = float(
            torch.sqrt(error_numerator / error_denominator).item()
        )
        self.qweight = packed.contiguous()
        self.qscales = qscales.contiguous()

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        if self.qweight.numel() == 0:
            raise RuntimeError("NF4Linear.quantize() must be called before forward().")
        packed = self.qweight.to(device=self.qweight.device, dtype=torch.int64)
        low = packed & 0x0F
        high = (packed >> 4) & 0x0F
        codes = torch.stack((low, high), dim=-1).reshape(self.qweight.shape[0], -1)

        if self.double_quant:
            scales = self.qscales.to(torch.float32) * self.scale_step
        else:
            scales = self.qscales.float()
        values = NF4_LEVELS.to(device=codes.device)[codes] * scales[:, None]
        result = values.reshape(-1)[: self._original_numel]
        result = result.reshape(self.out_features, self.in_features)
        return result.to(dtype=dtype) if dtype is not None else result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dequantized_weight.numel():
            weight = self.dequantized_weight.to(dtype=x.dtype)
        else:
            weight = self.dequantize(dtype=x.dtype)
        return F.linear(x, weight, self.bias)

    @torch.no_grad()
    def materialize_dequantized_weight(self) -> None:
        self.dequantized_weight = self.dequantize(dtype=torch.float32)

    @property
    def storage_bytes(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.qscales.numel() * self.qscales.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total


@torch.no_grad()
def quantize_frozen_linears(
    model: nn.Module,
    *,
    block_size: int,
    double_quant: bool,
) -> dict[str, float | int]:
    original_bytes = 0
    quantized_bytes = 0
    num_layers = 0
    weighted_error_denominator = 0.0
    weighted_error_numerator = 0.0

    def record_conversion(linear: nn.Linear) -> NF4Linear:
        nonlocal original_bytes, quantized_bytes, num_layers
        nonlocal weighted_error_denominator, weighted_error_numerator
        original_numel = linear.weight.numel()
        original_bytes += original_numel * linear.weight.element_size()
        quantized = NF4Linear.from_linear(
            linear,
            block_size=block_size,
            double_quant=double_quant,
        )
        quantized_bytes += quantized.storage_bytes
        num_layers += 1
        weight_norm_sq = float(linear.weight.detach().float().pow(2).sum().item())
        weighted_error_denominator += weight_norm_sq
        weighted_error_numerator += (
            quantized.reconstruction_relative_l2**2 * weight_norm_sq
        )
        return quantized

    skipped_modules = ["lm_head"]

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}".strip(".")
            if full_name.split(".")[-1] in skipped_modules:
                continue
            if isinstance(child, LoraLinear):
                base = child.base_layer
                if isinstance(base, nn.Linear):
                    child.base_layer = record_conversion(base)
                continue
            if type(child) is nn.Linear and not any(
                parameter.requires_grad for parameter in child.parameters()
            ):
                setattr(parent, name, record_conversion(child))
                continue
            visit(child, full_name)

    visit(model)
    global_relative_l2 = math.sqrt(
        weighted_error_numerator / max(weighted_error_denominator, 1e-12)
    )
    return {
        "method": "pure_pytorch_nf4_reference",
        "num_quantized_layers": num_layers,
        "block_size": block_size,
        "double_quant": int(double_quant),
        "skipped_modules": ",".join(skipped_modules),
        "linear_original_bytes": original_bytes,
        "linear_quantized_bytes": quantized_bytes,
        "linear_compression_ratio": original_bytes / max(quantized_bytes, 1),
        "reconstruction_relative_l2": global_relative_l2,
    }


@torch.no_grad()
def materialize_quantized_weights(model: nn.Module) -> int:
    layers = [module for module in model.modules() if isinstance(module, NF4Linear)]
    for layer in layers:
        layer.materialize_dequantized_weight()
    return len(layers)


def attach_lora(model: Any, config: RunConfig) -> Any:
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(config.target_modules),
        ),
    )
    model.config.use_cache = False
    return model


def load_tokenizer(model_source: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_model(
    model_source: str,
    device: torch.device,
    config: RunConfig,
    *,
    quantized: bool,
    cpu_dequant_cache: bool,
) -> tuple[Any, Any, dict[str, Any]]:
    tokenizer = load_tokenizer(model_source)
    use_bnb = quantized and device.type == "cuda" and has_bitsandbytes()
    if quantized and device.type == "cuda" and not use_bnb:
        raise RuntimeError(
            "CUDA QLoRA expects bitsandbytes. Install it or force CPU fallback."
        )

    if use_bnb:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=config.nf4_double_quant,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head"],
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_source,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
        model = attach_lora(model, config)
        quant_stats: dict[str, Any] = {"method": "bitsandbytes_nf4"}
    else:
        # CPU BF16 matmul is extremely slow in the current PyTorch build.
        # FP32 also gives the two variants identical adapter/optimizer dtypes.
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(
            model_source,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        model.to(device)
        model = attach_lora(model, config)
        if quantized:
            quant_stats = quantize_frozen_linears(
                model,
                block_size=config.nf4_block_size,
                double_quant=config.nf4_double_quant,
            )
            quant_stats["packed_model_storage_bytes"] = _unique_tensor_storage_bytes(
                model
            )
            if cpu_dequant_cache:
                materialize_quantized_weights(model)
                quant_stats["cpu_dequant_cache"] = 1
            else:
                quant_stats["cpu_dequant_cache"] = 0
        else:
            quant_stats = {"method": "none"}

    # Keep a small, stable FP32 adapter even when the frozen base is BF16.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.config.use_cache = False
    return model, tokenizer, quant_stats


@torch.no_grad()
def evaluate(
    model: Any,
    tokenizer: Any,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    label_ids = {
        label: tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS
    }
    id_to_label = {value: key for key, value in label_ids.items()}
    total_loss = 0.0
    total_response_tokens = 0
    correct = 0
    total = 0
    rows: list[dict[str, Any]] = []

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch, use_cache=False)
        response_tokens = int((batch["labels"] != -100).sum().item())
        total_loss += float(output.loss.item()) * response_tokens
        total_response_tokens += response_tokens

        # The final token is the supervised Q/C/P answer. In a causal LM,
        # its probability is produced by the logits one position earlier.
        answer_indices = batch["attention_mask"].sum(dim=1) - 1
        prediction_indices = answer_indices - 1
        batch_indices = torch.arange(batch["input_ids"].shape[0], device=device)
        prediction_logits = output.logits[batch_indices, prediction_indices]
        class_logits = prediction_logits[:, [label_ids[label] for label in LABELS]]
        probabilities = torch.softmax(class_logits, dim=-1)
        predictions = probabilities.argmax(dim=-1)
        expected_ids = batch["labels"][batch_indices, answer_indices]
        for row_index, (prediction, expected_id, probability) in enumerate(
            zip(predictions.tolist(), expected_ids.tolist(), probabilities.tolist())
        ):
            predicted_label = LABELS[prediction]
            expected_label = id_to_label[int(expected_id)]
            correct += int(predicted_label == expected_label)
            total += 1
            rows.append(
                {
                    "row": row_index,
                    "expected": expected_label,
                    "prediction": predicted_label,
                    "confidence": float(max(probability)),
                }
            )

    return {
        "loss": total_loss / max(total_response_tokens, 1),
        "accuracy": correct / max(total, 1),
        "predictions": rows,
    }


@torch.no_grad()
def predict_texts(
    model: Any,
    tokenizer: Any,
    texts: Iterable[str],
    device: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    label_ids = {
        label: tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS
    }
    results: list[dict[str, Any]] = []
    for text in texts:
        prompt = tokenizer.apply_chat_template(
            messages(text),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        output = model(**inputs, use_cache=False, num_logits_to_keep=1)
        logits = output.logits[0, -1, [label_ids[label] for label in LABELS]]
        probabilities = torch.softmax(logits.float(), dim=0)
        prediction = LABELS[int(probabilities.argmax().item())]
        results.append(
            {
                "text": text,
                "prediction": prediction,
                "confidence": float(probabilities.max().item()),
            }
        )
    return results


def linear_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        return max(0.0, (total_steps - step) / max(total_steps - warmup_steps, 1))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def save_adapter(model: Any, output_dir: Path) -> str | None:
    path = output_dir / "adapter"
    try:
        model.save_pretrained(path)
        return str(path.relative_to(ROOT))
    except Exception as error:  # The CPU reference base is intentionally not serializable.
        (output_dir / "adapter_save_error.txt").write_text(
            f"{type(error).__name__}: {error}\n",
            encoding="utf-8",
        )
        return None


@torch.no_grad()
def estimate_prompt_perplexity(
    model: Any,
    tokenizer: Any,
    texts: Iterable[str],
    device: torch.device,
) -> float:
    losses: list[float] = []
    for text in texts:
        prompt = tokenizer.apply_chat_template(
            messages(text),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        shifted = inputs["input_ids"][:, 1:]
        output = model(**inputs, use_cache=False, num_logits_to_keep=shifted.shape[1])
        logits = output.logits[:, :-1] if output.logits.shape[1] > shifted.shape[1] else output.logits
        if logits.shape[1] != shifted.shape[1]:
            continue
        losses.append(float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shifted.reshape(-1)).item()))
    return float(math.exp(sum(losses) / max(len(losses), 1)))


def train_variant(
    *,
    variant: str,
    model_source: str,
    train_items: list[dict[str, str]],
    val_items: list[dict[str, str]],
    config: RunConfig,
    output_dir: Path,
    max_steps: int | None = None,
    cpu_dequant_cache: bool = True,
) -> dict[str, Any]:
    seed_everything(config.seed)
    device = choose_device()
    process = psutil.Process()
    rss_before = process.memory_info().rss
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    load_started = time.perf_counter()
    model, tokenizer, quantization = build_model(
        model_source,
        device,
        config,
        quantized=variant == "qlora",
        cpu_dequant_cache=cpu_dequant_cache,
    )
    load_seconds = time.perf_counter() - load_started
    base_storage_bytes = int(
        quantization.get(
            "packed_model_storage_bytes",
            _unique_tensor_storage_bytes(model),
        )
    )
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    # Qwen2.5-0.5B-Instruct has 494,573,440 parameters. The quantized
    # reference path replaces frozen linear weights with packed buffers, so
    # counting model.parameters() after conversion would understate the model.
    total_count = 494_573_440

    pad_token_id = int(tokenizer.pad_token_id)
    train_encoded = [
        encode_example(tokenizer, item, config.max_length) for item in train_items
    ]
    val_encoded = [
        encode_example(tokenizer, item, config.max_length) for item in val_items
    ]
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_encoded,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=lambda batch: collate_batch(batch, pad_token_id),
    )
    val_loader = DataLoader(
        val_encoded,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, pad_token_id),
    )

    before = evaluate(model, tokenizer, val_loader, device)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    planned_steps = len(train_loader) * config.epochs
    if max_steps is not None:
        planned_steps = min(planned_steps, max_steps)
    scheduler = linear_warmup_scheduler(
        optimizer,
        warmup_steps=max(1, planned_steps // 10),
        total_steps=max(planned_steps, 1),
    )

    history: list[dict[str, float | int]] = []
    step_history: list[dict[str, float | int]] = []
    global_step = 0
    training_started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch in train_loader:
            if max_steps is not None and global_step >= max_steps:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch, use_cache=False)
            loss = output.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                config.grad_clip,
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            loss_value = float(loss.detach().item())
            epoch_losses.append(loss_value)
            step_history.append(
                {
                    "step": global_step,
                    "loss": loss_value,
                    "grad_norm": float(grad_norm),
                }
            )
            print(
                f"[{variant}] step={global_step} loss={loss_value:.4f} "
                f"grad={float(grad_norm):.3f}",
                flush=True,
            )
        validation = evaluate(model, tokenizer, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": sum(epoch_losses) / max(len(epoch_losses), 1),
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
        }
        history.append(row)
        print(f"[{variant}] {json.dumps(row, ensure_ascii=False)}", flush=True)
        if max_steps is not None and global_step >= max_steps:
            break

    training_seconds = time.perf_counter() - training_started
    after = evaluate(model, tokenizer, val_loader, device)
    demo_texts = [item["text"] for item in val_items[:3]]
    demos = predict_texts(model, tokenizer, demo_texts, device)
    adapter_path = save_adapter(model, output_dir / variant)
    peak_rss = process.memory_info().rss
    if device.type == "cuda":
        peak_memory_bytes = int(torch.cuda.max_memory_allocated())
        peak_memory_kind = "cuda_allocated"
    else:
        peak_memory_bytes = max(rss_before, peak_rss)
        peak_memory_kind = "process_rss_sample"

    result: dict[str, Any] = {
        "variant": variant,
        "label": (
            "QLoRA（NF4 4-bit 基座）"
            if variant == "qlora"
            else "LoRA（FP32 基座）"
            if device.type == "cpu"
            else "LoRA（BF16 基座）"
        ),
        "model_id": MODEL_ID,
        "model_source": model_source,
        "device": str(device),
        "quantization": quantization,
        "config": asdict(config),
        "load_seconds": load_seconds,
        "training_seconds": training_seconds,
        "optimizer_steps": global_step,
        "total_parameters": total_count,
        "trainable_parameters": trainable_count,
        "trainable_ratio": trainable_count / total_count,
        "base_storage_bytes": base_storage_bytes,
        "base_storage_mib": base_storage_bytes / 1024**2,
        "peak_memory_bytes": peak_memory_bytes,
        "peak_memory_mib": peak_memory_bytes / 1024**2,
        "peak_memory_kind": peak_memory_kind,
        "before": before,
        "after": after,
        "history": history,
        "step_history": step_history,
        "demos": demos,
        "adapter_path": adapter_path,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{variant}_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def plot_training_curves(results: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {
        "lora": {"loss": "#1769E0", "val": "#F59E0B", "accuracy": "#16A085"},
        "qlora": {"loss": "#8B5CF6", "val": "#EC4899", "accuracy": "#E67E22"},
    }
    figure_paths: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=180)
    fig.patch.set_facecolor("#F8FBFF")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.grid(axis="y", color="#DCE7F4", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A8B7C9")
        ax.tick_params(colors="#42526B", labelsize=10)

    for result in results:
        variant = result["variant"]
        steps = [row["step"] for row in result["step_history"]]
        step_losses = [row["loss"] for row in result["step_history"]]
        epochs = [row["epoch"] for row in result["history"]]
        val_losses = [row["validation_loss"] for row in result["history"]]
        axes[0].plot(
            steps,
            step_losses,
            color=colors[variant]["loss"],
            linewidth=2.2,
            marker="o",
            markersize=3.2,
            alpha=0.85,
            label=f"{result['label']} 训练损失",
        )
        steps_per_epoch = len(result["step_history"]) / max(len(result["history"]), 1)
        axes[0].plot(
            [step * steps_per_epoch for step in epochs],
            val_losses,
            color=colors[variant]["val"],
            linewidth=2.4,
            marker="s",
            markersize=6,
            label=f"{result['label']} 验证损失",
        )

        accuracies = [row["validation_accuracy"] for row in result["history"]]
        axes[1].plot(
            epochs,
            accuracies,
            color=colors[variant]["accuracy"],
            linewidth=3,
            marker="o",
            markersize=7,
            label=result["label"],
        )

    axes[0].set_title("训练损失与验证损失", color="#17324D", fontsize=14, pad=12)
    axes[0].set_xlabel("优化步", color="#42526B")
    axes[0].set_ylabel("回答 Token 交叉熵", color="#42526B")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_title("留出集准确率", color="#17324D", fontsize=14, pad=12)
    axes[1].set_xlabel("训练轮次 Epoch", color="#42526B")
    axes[1].set_ylabel("Accuracy", color="#42526B")
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].set_xticks(sorted({row["epoch"] for result in results for row in result["history"]}))
    axes[1].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    curve_path = output_dir / "training_curves.png"
    fig.savefig(curve_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    figure_paths.append(curve_path)

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    variants = [result["label"] for result in results]
    storage_mib = [result["base_storage_mib"] for result in results]
    colors_bar = ["#1769E0" if result["variant"] == "lora" else "#8B5CF6" for result in results]
    bars = ax.barh(variants, storage_mib, color=colors_bar, height=0.5)
    ax.bar_label(bars, labels=[f"{value:.1f} MiB" for value in storage_mib], padding=6)
    ax.set_xlabel("仅基座权重与 NF4 缓冲区的 Tensor 存储量（MiB）", color="#42526B")
    ax.set_title("量化带来的静态权重存储变化", color="#17324D", fontsize=15, pad=12)
    ax.grid(axis="x", color="#DCE7F4")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", colors="#17324D", labelsize=11)
    ax.tick_params(axis="x", colors="#42526B")
    fig.tight_layout()
    storage_path = output_dir / "storage_comparison.png"
    fig.savefig(storage_path, bbox_inches="tight")
    plt.close(fig)
    figure_paths.append(storage_path)
    return figure_paths


def run_comparison(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(max(1, min(8, args.threads or os.cpu_count() or 1)))
    config = RunConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
    )
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train_items = json.loads(
        (ROOT / "data" / "feedback_train.json").read_text(encoding="utf-8")
    )
    val_items = json.loads(
        (ROOT / "data" / "feedback_val.json").read_text(encoding="utf-8")
    )
    model_source = resolve_model_path(args.model_path)
    print(f"model_source={model_source}")
    print(f"device={choose_device()}")

    results: list[dict[str, Any]] = []
    for variant in args.variants:
        result = train_variant(
            variant=variant,
            model_source=model_source,
            train_items=train_items,
            val_items=val_items,
            config=config,
            output_dir=output_dir,
            max_steps=args.max_steps,
            cpu_dequant_cache=args.cpu_dequant_cache,
        )
        results.append(result)

    plot_training_curves(results, output_dir)
    comparison = {
        "model_id": MODEL_ID,
        "device": str(choose_device()),
        "config": asdict(config),
        "train_samples": len(train_items),
        "validation_samples": len(val_items),
        "results": results,
        "warning": (
            "CPU path uses a pure-PyTorch NF4 reference implementation. "
            "CUDA production path uses bitsandbytes kernels."
        ),
    }
    (output_dir / "comparison_metrics.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved comparison to {output_dir}")
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen2.5-0.5B-Instruct LoRA vs QLoRA comparison"
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--output-dir", default="artifacts/latest")
    parser.add_argument("--variants", nargs="+", choices=("lora", "qlora"), default=["lora", "qlora"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--cpu-dequant-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "CPU reference only: cache dequantized frozen weights after measuring "
            "NF4 storage. Disable for true on-the-fly dequantization."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_comparison(parse_args())
