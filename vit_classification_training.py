import argparse
import json
import os
import random
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from transformers import ViTForImageClassification, ViTImageProcessor


MODEL_NAME = "google/vit-base-patch16-224-in21k"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms():
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    image_mean = processor.image_mean
    image_std = processor.image_std
    input_size = processor.size["height"]

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=image_mean, std=image_std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=image_mean, std=image_std),
        ]
    )
    return train_transform, eval_transform


def stratified_split_indices(samples, val_fraction: float, seed: int):
    class_to_indices = {}
    for idx, (_, label) in enumerate(samples):
        class_to_indices.setdefault(label, []).append(idx)

    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []

    for indices in class_to_indices.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)

        val_count = max(1, int(round(len(shuffled) * val_fraction)))
        val_count = min(val_count, len(shuffled) - 1)

        val_indices.extend(shuffled[:val_count])
        train_indices.extend(shuffled[val_count:])

    return train_indices, val_indices


def build_dataloaders(
    data_dir: str, batch_size: int, num_workers: int, seed: int, val_fraction: float
):
    train_transform, eval_transform = build_transforms()

    train_root = os.path.join(data_dir, "train")
    train_dataset = datasets.ImageFolder(train_root, transform=train_transform)
    eval_train_dataset = datasets.ImageFolder(train_root, transform=eval_transform)
    class_names = train_dataset.classes

    train_indices, val_indices = stratified_split_indices(
        train_dataset.samples, val_fraction=val_fraction, seed=seed
    )

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(eval_train_dataset, val_indices)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=eval_transform)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    dataloaders = {
        "train": DataLoader(
            train_subset,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            **loader_kwargs,
        ),
        "val": DataLoader(val_subset, shuffle=False, **loader_kwargs),
        "test": DataLoader(test_dataset, shuffle=False, **loader_kwargs),
    }

    dataset_sizes = {
        "train": len(train_subset),
        "val": len(val_subset),
        "test": len(test_dataset),
    }

    return dataloaders, dataset_sizes, class_names


def freeze_backbone(model) -> None:
    for param in model.vit.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_last_blocks(model, num_blocks: int) -> None:
    if num_blocks <= 0:
        return

    for param in model.vit.layernorm.parameters():
        param.requires_grad = True

    for block in model.vit.encoder.layer[-num_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def build_optimizer(model, head_lr: float, backbone_lr: float, weight_decay: float):
    no_decay_terms = ("bias", "LayerNorm.weight", "layernorm.weight")
    named_params = list(model.named_parameters())

    param_groups = []
    for group_prefix, lr in (("classifier", head_lr), ("vit", backbone_lr)):
        group_params = [
            (name, param)
            for name, param in named_params
            if name.startswith(group_prefix)
        ]
        decay_params = [
            param
            for name, param in group_params
            if not any(term in name for term in no_decay_terms)
        ]
        no_decay_params = [
            param
            for name, param in group_params
            if any(term in name for term in no_decay_terms)
        ]

        if decay_params:
            param_groups.append(
                {
                    "params": decay_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                }
            )
        if no_decay_params:
            param_groups.append(
                {
                    "params": no_decay_params,
                    "lr": lr,
                    "weight_decay": 0.0,
                }
            )

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999))


def forward_logits(model, inputs, use_tta: bool):
    logits = model(pixel_values=inputs).logits
    if use_tta:
        flipped_inputs = torch.flip(inputs, dims=[3])
        flipped_logits = model(pixel_values=flipped_inputs).logits
        logits = (logits + flipped_logits) / 2.0
    return logits


def evaluate(model, dataloader, dataset_size, device, criterion, use_tta: bool = False):
    model.eval()
    running_loss = 0.0
    running_corrects = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = forward_logits(model, inputs, use_tta=use_tta)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels)

    loss = running_loss / dataset_size
    acc = running_corrects.double().item() / dataset_size
    return loss, acc


def train_model(
    model,
    dataloaders,
    dataset_sizes,
    device,
    criterion,
    optimizer,
    scheduler,
    num_epochs,
    warmup_epochs,
    unfreeze_last_n_blocks,
    grad_clip_norm,
    early_stopping_patience,
):
    best_model_wts = deepcopy(model.state_dict())
    best_val_acc = 0.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(num_epochs):
        if epoch == warmup_epochs:
            unfreeze_last_blocks(model, unfreeze_last_n_blocks)
            print(
                f"Switched to fine-tuning mode: unfroze last {unfreeze_last_n_blocks} ViT blocks."
            )

        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders["train"]:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(pixel_values=inputs).logits
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)
            loss.backward()

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels)

        train_loss = running_loss / dataset_sizes["train"]
        train_acc = running_corrects.double().item() / dataset_sizes["train"]
        val_loss, val_acc = evaluate(
            model, dataloaders["val"], dataset_sizes["val"], device, criterion
        )
        scheduler.step()

        is_better = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-8 and val_loss < best_val_loss
        )
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_model_wts = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        record = {
            "epoch": epoch + 1,
            "phase": "head_only" if epoch < warmup_epochs else "fine_tune",
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "head_lr": optimizer.param_groups[0]["lr"],
            "backbone_lr": optimizer.param_groups[-1]["lr"],
            "seconds": time.time() - epoch_start,
        }
        history.append(record)
        print(
            f"Epoch {epoch + 1}/{num_epochs} "
            f"phase={record['phase']} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"head_lr={record['head_lr']:.6f} backbone_lr={record['backbone_lr']:.6f} "
            f"time={record['seconds']:.2f}s"
        )

        if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
            print(
                f"Early stopping triggered after {epoch + 1} epochs without validation improvement."
            )
            break

    model.load_state_dict(best_model_wts)
    return model, history, best_val_acc, best_val_loss


def main():
    parser = argparse.ArgumentParser(description="Train a ViT classifier for pizza vs non-pizza.")
    parser.add_argument("--data-dir", default="/opt/project/dataset")
    parser.add_argument("--output-dir", default="/opt/project/tmp")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=12)
    parser.add_argument("--unfreeze-last-n-blocks", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--test-tta",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Average original and horizontally flipped logits during final test evaluation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataloaders, dataset_sizes, class_names = build_dataloaders(
        args.data_dir, args.batch_size, args.num_workers, args.seed, args.val_fraction
    )
    print(f"Classes found: {class_names}")
    print(f"Dataset sizes: {dataset_sizes}")

    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(class_names),
        id2label={idx: name for idx, name in enumerate(class_names)},
        label2id={name: idx for idx, name in enumerate(class_names)},
        ignore_mismatched_sizes=True,
    ).to(device)

    freeze_backbone(model)
    optimizer = build_optimizer(
        model,
        head_lr=args.head_learning_rate,
        backbone_lr=args.backbone_learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    model, history, best_val_acc, best_val_loss = train_model(
        model=model,
        dataloaders=dataloaders,
        dataset_sizes=dataset_sizes,
        device=device,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        unfreeze_last_n_blocks=args.unfreeze_last_n_blocks,
        grad_clip_norm=args.grad_clip_norm,
        early_stopping_patience=args.early_stopping_patience,
    )

    test_loss, test_acc = evaluate(
        model,
        dataloaders["test"],
        dataset_sizes["test"],
        device,
        criterion,
        use_tta=args.test_tta,
    )
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model_path = os.path.join(args.output_dir, "vit_model1.pth")
    metadata_path = os.path.join(args.output_dir, "vit_training_metadata.json")
    history_path = os.path.join(args.output_dir, "vit_training_history.json")

    torch.save(model.state_dict(), model_path)
    with open(history_path, "w", encoding="utf-8") as history_file:
        json.dump(history, history_file, indent=2)
    with open(metadata_path, "w", encoding="utf-8") as metadata_file:
        json.dump(
            {
                "model_name": MODEL_NAME,
                "class_names": class_names,
                "dataset_sizes": dataset_sizes,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "head_learning_rate": args.head_learning_rate,
                "backbone_learning_rate": args.backbone_learning_rate,
                "weight_decay": args.weight_decay,
                "label_smoothing": args.label_smoothing,
                "warmup_epochs": args.warmup_epochs,
                "unfreeze_last_n_blocks": args.unfreeze_last_n_blocks,
                "early_stopping_patience": args.early_stopping_patience,
                "gradient_clip_norm": args.grad_clip_norm,
                "val_fraction": args.val_fraction,
                "test_tta": args.test_tta,
                "best_validation_accuracy": best_val_acc,
                "best_validation_loss": best_val_loss,
                "test_loss": test_loss,
                "test_accuracy": test_acc,
            },
            metadata_file,
            indent=2,
        )

    print(f"Saved model to {model_path}")
    print(f"Saved training history to {history_path}")
    print(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    main()
