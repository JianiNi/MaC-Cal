# MaC-Cal

This repository provides a reference implementation of MaC-Cal, a mask-based classifier calibration method.

## Training

Run the commands from the repository root with Python 3.10 or 3.11, PyTorch 2.x, a matching torchvision build, NumPy and scikit-learn. The datasets are downloaded to `./data` on first use.

MaC-Cal follows a two-stage training procedure. Use the same seed in both stages to keep the training and validation splits identical.

### Stage 1: Standard model training

Train the feature extractor and classifier jointly using cross-entropy loss.

```bash
python train_stage1.py --dataset cifar100 --model resnet50 --loss CE -b 128 -e 350 --lr 0.1 --seed 1
```

### Stage 2: Classifier retraining with masking

Use the Stage 1 checkpoint with the highest validation accuracy to retrain the classifier with stochastic masking and adaptive sparsity.

```bash
python train_stage2.py --save-path Save/cifar100/resnet50/CE.model --gamma 0.6 -b 128 -e 40 --lr 0.1 --seed 1
```

For CIFAR-10, replace `cifar100` with `cifar10` in the commands and paths, and use `--gamma 0.7`.

## Evaluation

```bash
python evaluate.py --save-path <model_path>
```

Use `Save/cifar100/resnet50/CE.model` for Stage 1 or `Save/cifar100/resnet50/CE_mask.model` for dense inference after Stage 2. Keep the directory layout and use only trusted checkpoints. Accuracy, confidence and calibration errors are fractions.

## Implementation notes

The implementation was reconstructed from the available code and the paper and has not been fully re-evaluated under the original experimental settings.
