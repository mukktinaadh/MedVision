"""PyTorch Dataset for medical images and text."""
import torch
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
from pathlib import Path
from typing import Dict, Optional
from transformers import ViTImageProcessor, AutoTokenizer


class MedVisionDataset(Dataset):
    """Dataset for multimodal medical data."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        image_processor=None,
        tokenizer=None,
        max_length: int = 512
    ):
        """
        Args:
            data_dir: Directory containing images and metadata.csv
            split: "train", "val", or "test"
            image_processor: ViT image processor
            tokenizer: Text tokenizer
            max_length: Max text length
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_length = max_length

        # Load metadata
        metadata_path = self.data_dir / "metadata.csv"
        self.df = pd.read_csv(metadata_path)

        # Filter by split if column exists
        if "split" in self.df.columns:
            self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        # Initialize processors
        self.image_processor = image_processor or ViTImageProcessor.from_pretrained(
            "google/vit-base-patch16-224"
        )
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            "emilyalsentzer/Bio_ClinicalBERT"
        )

        # Label mapping
        self.label_map = {
            "Normal": 0,
            "Pneumonia": 1,
            "Effusion": 2,
            "Cardiomegaly": 3,
            "Atelectasis": 4
        }

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        row = self.df.iloc[idx]

        # Load and process image
        image_path = self.data_dir / row["image_path"]
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.image_processor(image, return_tensors="pt")["pixel_values"][0]

        # Process text
        clinical_notes = row["clinical_notes"]
        encoded = self.tokenizer(
            clinical_notes,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Get label
        label = self.label_map[row["condition"]]

        return {
            "pixel_values": pixel_values,
            "input_ids": encoded["input_ids"][0],
            "attention_mask": encoded["attention_mask"][0],
            "labels": torch.tensor(label, dtype=torch.long),
            "image_path": str(image_path),
            "text": clinical_notes
        }
