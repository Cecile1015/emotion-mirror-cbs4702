"""Train and evaluate the six-class model with the project's official splits."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.optim import Adafactor
from torch.utils.data import DataLoader
from transformers import DebertaV2Model, RobertaModel, get_linear_schedule_with_warmup

from src.config import LABELS, MODELS_DIR, SEED, set_seed
from src.data import load_splits
from src.dual_encoder import (
    CHECKPOINT_ARCHITECTURE,
    DEBERTA_MODEL,
    ROBERTA_MODEL,
    DualEncoderEmotion,
    EmotionTokenizer,
)
from src.evaluate import compute_metrics, evaluate


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def move_inputs(inputs: dict, device: torch.device) -> dict:
    return {
        name: {key: tensor.to(device) for key, tensor in value.items()}
        if isinstance(value, dict) else value.to(device)
        for name, value in inputs.items()
    }


def make_loader(frame, tokenizer, batch_size: int, shuffle: bool = False) -> DataLoader:
    examples = list(zip(frame["text"], frame["label"]))

    def collate(rows):
        texts, labels = zip(*rows)
        return tokenizer(list(texts)), torch.tensor(labels, dtype=torch.long)

    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.inference_mode()
def predict(model, loader, device, amp_dtype) -> np.ndarray:
    model.eval()
    probabilities = []
    for inputs, _ in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(**move_inputs(inputs, device))
        probabilities.append(logits.float().softmax(dim=-1).cpu().numpy())
    return np.concatenate(probabilities)


def train(args) -> None:
    if args.max_length < 2:
        raise ValueError("Maximum length must allow at least the two special tokens")
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Choose an empty checkpoint directory: {args.output_dir}")

    frames = load_splits()
    tokenizer = EmotionTokenizer(args.roberta, args.deberta, args.max_length)
    model = DualEncoderEmotion(
        RobertaModel.from_pretrained(args.roberta, add_pooling_layer=False),
        DebertaV2Model.from_pretrained(args.deberta),
    ).to(device)
    if device.type == "cuda":
        for encoder in model.encoders.values():
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    loaders = {
        split: make_loader(frame, tokenizer, args.batch_size, shuffle=split == "train")
        for split, frame in frames.items()
    }
    train_loader = loaders["train"]
    encoder_parameters = list(model.encoders.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    other_parameters = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = Adafactor(
        [{"params": encoder_parameters, "lr": 2e-5}, {"params": other_parameters, "lr": 3e-4}],
        eps=(None, 1.0), weight_decay=0.01, foreach=False,
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, encoder in model.encoders.items():
        directory = args.output_dir / name
        encoder.config.save_pretrained(directory)
        tokenizer.tokenizers[name].save_pretrained(directory, legacy_format=False)

    checkpoint = args.output_dir / "model.safetensors"
    pending_checkpoint = checkpoint.with_suffix(".tmp")
    info_path = args.output_dir / "training_info.json"
    best_epoch, best_f1, history = 0, -1.0, []
    best_validation = None
    train_size = len(frames["train"])
    validation_labels = frames["validation"]["label"].to_numpy()
    print(
        f"Training on {device} with {train_size:,} examples, "
        f"{steps_per_epoch} optimizer steps per epoch", flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for batch_index, (inputs, labels) in enumerate(train_loader):
            group = batch_index // args.accumulation_steps
            group_size = args.batch_size * args.accumulation_steps
            group_examples = min(group_size, train_size - group * group_size)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(**move_inputs(inputs, device))
                loss = F.cross_entropy(logits.float(), labels.to(device), reduction="sum")
            scaler.scale(loss / group_examples).backward()
            loss_sum += loss.detach()

            end_group = (batch_index + 1) % args.accumulation_steps == 0
            if end_group or batch_index + 1 == len(train_loader):
                if not loss_sum.isfinite().item():
                    raise FloatingPointError(
                        f"Non-finite training loss in epoch {epoch}, step {group + 1}"
                    )
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if (group + 1) % 25 == 0 or group == 0:
                    print(f"Epoch {epoch} step {group + 1}/{steps_per_epoch}", flush=True)

        train_loss = loss_sum.item() / train_size
        validation = predict(model, loaders["validation"], device, amp_dtype)
        metrics = compute_metrics(validation_labels, validation.argmax(axis=1))
        macro_f1 = metrics["macro_f1"]
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "validation_macro_f1": macro_f1, "validation_accuracy": metrics["accuracy"],
        })
        print(f"Epoch {epoch} validation macro-F1 {macro_f1:.4f}", flush=True)
        if macro_f1 > best_f1:
            best_epoch, best_f1 = epoch, macro_f1
            best_validation = validation
            # cuDNN packs LSTM weights into shared storage on CUDA.
            state = {
                name: tensor.to("cpu", copy=True, memory_format=torch.contiguous_format)
                for name, tensor in model.state_dict().items()
            }
            save_file(state, pending_checkpoint)
            del state
            pending_checkpoint.replace(checkpoint)
        info = {
            "architecture": CHECKPOINT_ARCHITECTURE,
            "labels": LABELS, "max_length": args.max_length, "seed": args.seed,
            "encoders": {"roberta": args.roberta, "deberta": args.deberta},
            "batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps,
            "best_epoch": best_epoch, "history": history,
        }
        pending_info = info_path.with_suffix(".tmp")
        pending_info.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        pending_info.replace(info_path)

    del optimizer, scheduler
    model.load_state_dict(load_file(checkpoint))
    test_probabilities = predict(model, loaders["test"], device, amp_dtype)
    for split, probabilities in (("validation", best_validation), ("test", test_probabilities)):
        frame = frames[split]
        evaluate(
            CHECKPOINT_ARCHITECTURE, frame["label"].to_numpy(), probabilities.argmax(axis=1), split=split,
            y_proba=probabilities, texts=frame["text"].tolist(),
            notes=f"Six-class cross-entropy, epoch {best_epoch} selected by validation macro-F1.",
            save=not args.no_save_results,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roberta", default=ROBERTA_MODEL, help="RoBERTa model ID or local path")
    parser.add_argument("--deberta", default=DEBERTA_MODEL, help="DeBERTa model ID or local path")
    parser.add_argument("--device", help="PyTorch device (default: CUDA if available, otherwise CPU)")
    parser.add_argument("--epochs", type=positive_int, default=3)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--accumulation-steps", type=positive_int, default=8)
    parser.add_argument("--max-length", type=positive_int, default=128)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR / "dual_encoder" / "single_head")
    parser.add_argument("--no-save-results", action="store_true", help="Print metrics without writing result files")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
