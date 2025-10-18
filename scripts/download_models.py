#!/usr/bin/env python3
"""Download pretrained models for MedVision."""
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import ViTModel, ViTImageProcessor, AutoModel, AutoTokenizer
import torch

def main():
    print("="*70)
    print("Downloading MedVision Pretrained Models")
    print("="*70)
    print("\nThis will download ~500MB of model weights.")
    print("It may take 5-10 minutes depending on internet speed.\n")

    models_dir = Path("data/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    # Download Vision Transformer
    print("1/2 Downloading Vision Transformer (ViT-Base-16)...")
    print("    Source: google/vit-base-patch16-224")
    try:
        vit_model = ViTModel.from_pretrained("google/vit-base-patch16-224")
        vit_processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

        vit_model.save_pretrained(models_dir / "vit-base")
        vit_processor.save_pretrained(models_dir / "vit-base")
        print("    ✓ Saved to data/models/vit-base/")
        print(f"    ✓ Parameters: {sum(p.numel() for p in vit_model.parameters()):,}")
    except Exception as e:
        print(f"    ❌ Error: {e}")
        return

    print()

    # Download ClinicalBERT
    print("2/2 Downloading ClinicalBERT...")
    print("    Source: emilyalsentzer/Bio_ClinicalBERT")
    try:
        bert_model = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        bert_tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

        bert_model.save_pretrained(models_dir / "clinicalbert")
        bert_tokenizer.save_pretrained(models_dir / "clinicalbert")
        print("    ✓ Saved to data/models/clinicalbert/")
        print(f"    ✓ Parameters: {sum(p.numel() for p in bert_model.parameters()):,}")
    except Exception as e:
        print(f"    ❌ Error: {e}")
        return

    print()
    print("="*70)
    print("✅ All models downloaded successfully!")
    print("="*70)
    print(f"\nModels saved to: {models_dir.absolute()}")
    print("\nNext steps:")
    print("  1. Generate test data: python scripts/generate_synthetic_data.py")
    print("  2. Run demo: streamlit run ui/streamlit_app.py")
    print("="*70)

if __name__ == "__main__":
    main()
