Report: Changes From the Original Code and Their Effect on Accuracy

1. Final Result

After modifying the original code, the final model performance was:

1. Best validation accuracy: `0.9826`
2. Test accuracy: `0.9750`
3. Test loss: `0.2858`
4. Weighted precision: `0.975047504750475`
5. Weighted recall: `0.9750`
6. Weighted F1-score: `0.9749993749843746`

These results show that the Vision Transformer model performed well on the pizza / not-pizza classification task.

2. What Was Missing in the Original Code

The original project code was incomplete for a full experiment.

2.1 Original Training Script

The original training script had these limitations:

1. It loaded only the training dataset.
2. It did not create a validation split.
3. It did not evaluate the test set after training.
4. It did not track the best model.
5. It saved only the model weights.

2.2 Original Inference Script

The original inference script also had major limitations:

1. It loaded the model.
2. It loaded the saved weights.
3. It did not run full inference on the test dataset.
4. It did not compute accuracy, precision, recall, or F1-score.
5. It did not generate a confusion matrix.
6. It did not save prediction outputs.

Because of this, the original version could not fully show how good the model was.

3. Changes Made to the Training Code

3.1 Added a Validation Split

I changed the training pipeline so that the original training data was split into:

1. training set
2. validation set

This helped because validation accuracy made it possible to check whether the model was improving correctly and not only memorizing the training data.

3.2 Added Better Preprocessing for ViT

I updated the preprocessing so it matched the Vision Transformer model more closely.

The changes included:

1. random resized crop
2. random horizontal flip
3. resize and center crop for evaluation
4. normalization using the ViT image processor mean and standard deviation

This helped accuracy because the input images became more suitable for the pretrained ViT model.

3.3 Trained the Classifier Layer for the New Task

The model was changed to classify:

1. `not_pizza`
2. `pizza`

The ViT backbone was frozen and the classifier layer was trained for the binary classification task.

This helped because the pretrained backbone already contains useful visual features, so training only the final classifier is stable and efficient for a small dataset.

3.4 Added Epoch-by-Epoch Metric Tracking

The modified training code prints:

1. training loss
2. training accuracy
3. validation loss
4. validation accuracy

This helped because I could monitor performance at every epoch and confirm that the model was learning properly.

3.5 Saved the Best Model

I changed the code so that the best model is kept based on validation accuracy instead of only saving the final epoch.

This helped because the final saved model corresponds to the strongest validation performance.

3.6 Added Final Test Evaluation

The modified training code now evaluates the test set and reports:

1. test loss: `0.2858`
2. test accuracy: `0.9750`

This helped because the final model performance could be measured directly on unseen data.

4. Changes Made to the Inference Code

4.1 Completed the Full Inference Process

The original inference file did not fully process the test dataset.  
I changed it so the script now runs prediction on the whole test set.

This helped because it made the model output usable for evaluation.

4.2 Added Evaluation Metrics

The modified inference script now calculates:

1. accuracy: `0.9750`
2. weighted precision: `0.975047504750475`
3. weighted recall: `0.9750`
4. weighted F1-score: `0.9749993749843746`

This helped because accuracy alone is not enough to describe model quality. The extra metrics provide a more complete evaluation.

4.3 Added Confusion Matrix Generation

The modified inference code saves:

1. `vit_confusion_matrix.png`

This helped because the confusion matrix visually shows how well the model separated pizza and non-pizza images.

4.4 Added Output Saving

The inference script now saves:

1. `vit_inference_metrics.json`
2. `vit_sample_predictions.json`

This helped because the results are easier to inspect and easier to use in the final report.

5. Stability and Runtime Fixes

5.1 Changed `num_workers` to 0

I changed the default worker setting to:

1. `--num-workers 0`

This helped because Docker had shared-memory issues when multiple DataLoader workers were used. With this setting, training and inference finished successfully.

5.2 Increased Docker Shared Memory

I added this Docker setting:

1. `shm_size: "8gb"`

This helped reduce shared-memory related problems.

5.3 Fixed Dependency Compatibility

I changed the transformers dependency to:

1. `transformers<4.42`

This helped because it made the ViT code compatible with the installed PyTorch version and allowed the scripts to run correctly.

6. How These Changes Helped the Final Accuracy

The code changes improved the final result in several ways:

1. Validation splitting made model selection more reliable.
2. Better preprocessing made the input more suitable for ViT.
3. Data augmentation improved generalization.
4. Best-model saving prevented weaker checkpoints from being used.
5. Stable Docker and worker settings allowed the full experiment to complete successfully.
6. Full inference made the final performance measurable.

Because of these changes, the final result reached:

1. Validation accuracy: `98.26%`
2. Test accuracy: `97.50%`
3. Weighted F1-score: `97.50%`

7. Conclusion

Compared with the original code, the final version is much more complete and much more useful.

The original version could not fully evaluate the model, but the modified version now includes:

1. validation monitoring
2. proper training output
3. test evaluation
4. full inference
5. confusion matrix generation
6. saved metrics and prediction files
7. better runtime stability

In conclusion, the code changes improved both the stability of the system and the final performance of the model, leading to strong accuracy on the pizza / not-pizza dataset.
