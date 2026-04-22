# ViT Script Change Report

## Compared Files

Original files:
- `/Users/areeyakhaowaiyakul/Downloads/dlclassvit-main2/src/vit_classification_training.py`
- `/Users/areeyakhaowaiyakul/Downloads/dlclassvit-main2/src/vit_classification_inference.py`

Current files:
- `/Users/areeyakhaowaiyakul/dlclassvit-main1/src/vit_classification_training.py`
- `/Users/areeyakhaowaiyakul/dlclassvit-main1/src/vit_classification_inference.py`

## Executive Summary

The current version is a major upgrade from the original baseline. The original training script was a minimal prototype with hard-coded paths, fixed class count, no validation split, and no test evaluation. The original inference script was incomplete because it only loaded a model and switched to evaluation mode, but did not run predictions or report metrics.

The current version turns both scripts into reusable command-line programs. It adds dataset discovery, validation and test evaluation, reproducibility controls, dynamic class handling, structured output files, and measurable inference results.

## What Changed In Training

### 1. Script structure

Original:
- Runs immediately at import time.
- Uses hard-coded paths such as `/opt/project/dataset/XXX` and `/opt/project/tmp/vit_model1.pth`.

Current:
- Wraps the workflow in `main()`.
- Uses `argparse` so data path, output path, epoch count, batch size, workers, learning rate, and seed can be changed from the command line.

Impact:
- The current training script is reusable and easier to run in different environments.

### 2. Data pipeline

Original:
- Loads only the `train` folder.
- Does not actually load a validation set even though a `val` transform exists.
- Has no test-set evaluation.

Current:
- Loads `train` and `test`.
- Splits the training set into train and validation subsets with an 80/20 split.
- Uses a separate evaluation transform for validation and test.

Impact:
- The model can now be monitored on validation data during training and evaluated on a real held-out test set after training.

### 3. Reproducibility

Original:
- No random seed control.

Current:
- Adds `set_seed()` for Python, NumPy, and PyTorch.
- Uses a fixed generator seed for the train/validation split.

Impact:
- Results are more repeatable across runs.

### 4. Model configuration

Original:
- Uses `ViTFeatureExtractor`.
- Creates the model with `num_labels=3`.

Current:
- Uses `ViTImageProcessor`, which is the newer API.
- Detects class names from the dataset and sets `num_labels=len(class_names)`.
- Stores `id2label` and `label2id`.
- Uses `ignore_mismatched_sizes=True`.

Impact:
- The model now matches the actual dataset automatically.
- This matters because the current dataset has 2 classes: `not_pizza` and `pizza`.

### 5. Optimization logic

Original:
- Freezes all parameters, unfreezes the classifier, but still passes `model.parameters()` to Adam.

Current:
- Freezes `model.vit` and optimizes only `model.classifier.parameters()`.

Impact:
- The optimizer is now aligned with the intended fine-tuning strategy and is cleaner semantically.

### 6. Evaluation during training

Original:
- Tracks only training loss and training accuracy.
- No best-model checkpoint selection.

Current:
- Adds a separate `evaluate()` function.
- Tracks training loss, training accuracy, validation loss, validation accuracy, and epoch runtime.
- Keeps the weights with the best validation accuracy.

Impact:
- The current script can detect overfitting and restore the best-performing model instead of simply saving the last epoch.

### 7. Saved artifacts

Original:
- Saves only `vit_model1.pth`.

Current:
- Saves `vit_model1.pth`
- Saves `vit_training_history.json`
- Saves `vit_training_metadata.json`

Impact:
- The training run is now documented and auditable.

## What Changed In Inference

### 1. Script completeness

Original:
- Loads the model.
- Loads weights.
- Calls `model.eval()`.
- Stops there.

Current:
- Builds a test dataloader.
- Runs batched prediction on the full test set.
- Computes accuracy, weighted precision, weighted recall, and weighted F1.
- Builds and saves a confusion matrix.
- Saves per-image predictions to JSON.

Impact:
- The current inference script actually performs evaluation and produces evidence of model quality.

### 2. Configuration

Original:
- Uses hard-coded paths.
- Uses a fixed `num_labels=3`.

Current:
- Uses command-line arguments for data directory, output directory, weights path, batch size, and worker count.
- Detects the class list from the dataset and creates a matching classifier head.

Impact:
- The current inference script is portable and compatible with the actual dataset.

### 3. Output artifacts

Original:
- Produces no metrics file, no confusion matrix, and no prediction log.

Current:
- Saves `vit_inference_metrics.json`
- Saves `vit_sample_predictions.json`
- Saves `vit_confusion_matrix.png`

Impact:
- The current script produces both quantitative and visual evaluation outputs.

## Output Comparison

### Training output

Original console behavior:
- Prints one line per epoch with training loss and accuracy only.
- Prints `Model saved to vit_model1.pth` at the end.

Example format:

```text
Epoch 0/99 Train Loss: ... Acc: ... Time: ...
Model saved to vit_model1.pth
```

Current console behavior:
- Prints the device.
- Prints detected classes and dataset sizes.
- Prints one line per epoch with training loss, training accuracy, validation loss, validation accuracy, and epoch time.
- Prints best validation accuracy, test loss, test accuracy, and all saved output paths.

Example format:

```text
Using device: cuda
Classes found: ['not_pizza', 'pizza']
Dataset sizes: {'train': 1149, 'val': 287, 'test': 200}
Epoch 1/10 train_loss=... train_acc=... val_loss=... val_acc=... time=...s
...
Best validation accuracy: ...
Test loss: ...
Test accuracy: ...
Saved model to ...
Saved training history to ...
Saved metadata to ...
```

### Inference output

Original console behavior:
- No prediction output.
- No metrics output.
- No saved evaluation artifacts.

Current console behavior:
- Prints the device and classes.
- Prints JSON metrics.
- Prints the saved paths for the confusion matrix, metrics JSON, and predictions JSON.

Example format:

```text
Using device: cuda
Classes found: ['not_pizza', 'pizza']
{
  "accuracy": 0.975,
  "precision_weighted": 0.975047504750475,
  "recall_weighted": 0.975,
  "f1_weighted": 0.9749993749843746
}
Saved confusion matrix to ...
Saved metrics to ...
Saved predictions to ...
```

## Verified Current Output

Based on the generated files in `/Users/areeyakhaowaiyakul/dlclassvit-main1/tmp`:

- Classes detected: `['not_pizza', 'pizza']`
- Dataset sizes: `train=1149`, `val=287`, `test=200`
- Best validation accuracy: `0.9826`
- Test loss: `0.2858`
- Test accuracy: `0.9750`
- Weighted precision: `0.9750`
- Weighted recall: `0.9750`
- Weighted F1: `0.9750`

Confusion matrix summary:

```text
               Predicted
               not_pizza  pizza
True not_pizza     98       2
True pizza          3      97
```

Total test mistakes:
- `5` wrong predictions out of `200` test images

Misclassification breakdown:
- `2` images of `not_pizza` were predicted as `pizza`
- `3` images of `pizza` were predicted as `not_pizza`

## Important Compatibility Note

The original scripts are not directly runnable in the current environment without edits because:

- They expect `/opt/project/...` paths, but that directory does not exist here.
- They are written for a 3-class classifier.
- The current dataset has 2 classes.
- The saved current model weights have classifier shapes `[2, 768]` and `[2]`, so they do not match the original inference script's fixed 3-class setup.

This means the output comparison is partly behavioral:
- The original training script would provide limited training-only logs if manually fixed.
- The original inference script, as written, does not produce evaluation results.
- The current version produces complete training and inference reports with test metrics and saved artifacts.

## Conclusion

Your changes are not just small edits. You transformed the code from a prototype into a more complete training and evaluation pipeline.

The most important improvements are:
- dynamic 2-class handling instead of fixed 3-class assumptions
- proper validation and test evaluation
- reproducibility controls
- best-model selection
- saved JSON metadata and prediction logs
- a complete inference workflow with measurable output

In short, the original code mainly trained and saved a model, while your current version trains, validates, tests, documents, and explains the model's performance.
