import argparse
import json
import os

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import ViTForImageClassification, ViTImageProcessor


MODEL_NAME = "google/vit-base-patch16-224-in21k"


def build_test_loader(data_dir: str, batch_size: int, num_workers: int):
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    image_mean = processor.image_mean
    image_std = processor.image_std
    input_size = processor.size["height"]

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=image_mean, std=image_std),
        ]
    )
    dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)

    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    loader = DataLoader(dataset, **loader_kwargs)
    return dataset, loader


def forward_logits(models, inputs, use_tta: bool):
    ensemble_logits = None
    for model in models:
        logits = model(pixel_values=inputs).logits
        if use_tta:
            flipped_inputs = torch.flip(inputs, dims=[3])
            flipped_logits = model(pixel_values=flipped_inputs).logits
            logits = (logits + flipped_logits) / 2.0

        if ensemble_logits is None:
            ensemble_logits = logits
        else:
            ensemble_logits = ensemble_logits + logits

    return ensemble_logits / len(models)


def main():
    parser = argparse.ArgumentParser(description="Run ViT inference on the pizza test set.")
    parser.add_argument("--data-dir", default="/opt/project/dataset")
    parser.add_argument("--output-dir", default="/opt/project/tmp")
    parser.add_argument(
        "--weights",
        nargs="+",
        default=["/opt/project/tmp/vit_model1.pth"],
        help="One or more checkpoint paths to average at inference time.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Average original and horizontally flipped logits.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset, dataloader = build_test_loader(args.data_dir, args.batch_size, args.num_workers)
    class_names = dataset.classes
    print(f"Classes found: {class_names}")
    print(f"Using TTA: {args.tta}")

    models = []
    for weight_path in args.weights:
        model = ViTForImageClassification.from_pretrained(
            MODEL_NAME,
            num_labels=len(class_names),
            id2label={idx: name for idx, name in enumerate(class_names)},
            label2id={name: idx for idx, name in enumerate(class_names)},
            ignore_mismatched_sizes=True,
        )
        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        models.append(model)

    print(f"Ensemble size: {len(models)}")

    y_true = []
    y_pred = []
    sample_predictions = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = forward_logits(models, inputs, use_tta=args.tta)
            predictions = outputs.argmax(dim=1).cpu()

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.tolist())

    for image_path, true_idx, pred_idx in zip(dataset.samples, y_true, y_pred):
        sample_predictions.append(
            {
                "file": image_path[0],
                "true_label": class_names[true_idx],
                "predicted_label": class_names[pred_idx],
            }
        )

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "tta": args.tta,
        "ensemble_size": len(models),
        "weights": args.weights,
    }

    print(json.dumps(metrics, indent=2))

    confusion = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("ViT Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()

    confusion_path = os.path.join(args.output_dir, "vit_confusion_matrix.png")
    metrics_path = os.path.join(args.output_dir, "vit_inference_metrics.json")
    predictions_path = os.path.join(args.output_dir, "vit_sample_predictions.json")

    plt.savefig(confusion_path)
    plt.close()

    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    with open(predictions_path, "w", encoding="utf-8") as predictions_file:
        json.dump(sample_predictions, predictions_file, indent=2)

    print(f"Saved confusion matrix to {confusion_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved predictions to {predictions_path}")


if __name__ == "__main__":
    main()
