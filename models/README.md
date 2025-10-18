# Model Checkpoints

Trained model weights will be stored in this directory.

## Download Pretrained Models

Run:
```bash
python scripts/download_models.py
```

This downloads:
- Vision Transformer (ViT-Base-16) - ~350MB
- ClinicalBERT - ~440MB

## Training Your Own

```bash
python medvision/training/train.py --data_dir data/synthetic --epochs 10
```

Models will be saved to `outputs/best_model.pth`
