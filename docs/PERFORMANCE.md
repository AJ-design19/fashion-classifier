# Improving model performance

Accuracy on Fashion-MNIST is usually reported as the main metric. A well-tuned CNN typically reaches about 92 to 94 percent on the test set. Below are the techniques, grouped by where they apply in the pipeline, with notes on whether this project already uses them.

## Data

| Technique | Status | Effect |
|---|---|---|
| Train/validation split with the validation set never augmented | Implemented (`data/loader.py`) | Gives an unbiased measure for model selection |
| Data augmentation: horizontal flip, small rotation, translation, scale | Implemented | Reduces overfitting; the model sees more variations of each item |
| Normalisation with dataset mean and standard deviation | Implemented | Stabilises gradients |
| Class-balance check | Implemented (`analysis/eda.py`) | Shows whether some classes need more data |
| Preprocessing that matches training for photos (resize, invert bright backgrounds) | Implemented (`data/preprocessing.py`) | Keeps real-world photos close to the training distribution |

**Next steps:** for real photos rather than Fashion-MNIST thumbnails, use a dataset such as DeepFashion or a custom labelled set, and apply colour jitter and random crops.

## Model

| Technique | Status | Effect |
|---|---|---|
| Batch normalisation after each convolution | Implemented | Faster, more stable training |
| Stacked 3x3 convolutions with increasing channel counts | Implemented | Learns hierarchical features (edges, textures, shapes) |
| Dropout in the classifier head | Implemented (`dropout: 0.3`) | Regularisation |
| Global average pooling instead of a large flatten | Not implemented | Fewer parameters and better generalisation on larger images |
| Residual connections (ResNet-style) | Not implemented | Allows deeper networks without degradation |
| Transfer learning from a pretrained backbone (for example ResNet-18 or MobileNetV3) | Not implemented | Large gains on small datasets; needs 3-channel, larger inputs |

## Optimisation and training

| Technique | Status | Effect |
|---|---|---|
| AdamW optimiser with weight decay | Implemented | Better generalisation than plain Adam |
| Cosine learning-rate schedule | Implemented | Smooth decay that often ends with a better minimum |
| Label smoothing (0.05) | Implemented | Reduces overconfidence |
| Early stopping on validation accuracy | Implemented (patience 4) | Prevents wasted epochs and overfitting |
| Best-checkpoint selection | Implemented | Uses the best epoch, not the last one |
| Mixed precision (AMP) | Implemented, CUDA only | About 1.5 to 2x faster training on GPUs |
| Learning-rate warmup | Not implemented | Helps when using large batches or deep networks |
| Hyperparameter search (Optuna, Ray Tune) | Not implemented | Finds better learning rates, dropout and batch sizes |

**Experiments to try, in order of expected gain:**
1. Increase epochs to 30 and let early stopping decide.
2. Try learning rates 3e-4, 1e-3 and 3e-3.
3. Add residual blocks or switch to a pretrained backbone.

## Inference

| Technique | Status | Effect |
|---|---|---|
| Model loaded once at startup, not per request | Implemented (`create_app`) | Removes load latency from each request |
| `eval()` mode and `no_grad` during inference | Implemented | Correct BatchNorm and Dropout behaviour; lower memory use |
| Batch prediction endpoint | Implemented | Higher throughput per request |
| Dynamic quantisation to INT8 for CPU serving | Not implemented | Roughly 2 to 4x smaller model and faster CPU inference, with a small accuracy cost |
| Export to ONNX and serve with ONNX Runtime | Not implemented | Faster CPU inference and no PyTorch dependency at serving time |
| Response caching for repeated images | Not implemented | Avoids recomputation for duplicate requests |

## How to measure a change

1. Run `make train` and record `artifacts/reports/metrics.json` as the baseline.
2. Change one thing in `configs/config.yaml` or the model.
3. Re-run and compare `test.accuracy`, `test.macro_f1` and the per-class F1 values.
4. Keep the change only if the improvement is larger than the run-to-run variation. Run with two or three seeds to estimate that variation.
5. Look at the confusion matrix. The Shirt, T-shirt and Pullover classes are usually the hardest to separate, so improvements there matter most.
