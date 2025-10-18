"""Inference engine for MedVision."""
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, Union, Optional
from transformers import ViTImageProcessor, AutoTokenizer

from medvision.models.fusion_model import MultimodalFusionModel
from medvision.explainability.gradcam import GradCAM, visualize_gradcam
from medvision.explainability.text_explainer import TextExplainer


class MedVisionPredictor:
    """Complete inference pipeline."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu"
    ):
        """
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run on
        """
        self.device = torch.device(device)

        # Initialize model
        self.model = MultimodalFusionModel(num_classes=5)

        # Load checkpoint if provided
        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded model from {model_path}")

        self.model = self.model.to(self.device)
        self.model.eval()

        # Initialize processors
        self.image_processor = ViTImageProcessor.from_pretrained(
            "google/vit-base-patch16-224"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            "emilyalsentzer/Bio_ClinicalBERT"
        )

        # Initialize explainability modules
        self.gradcam = GradCAM(self.model)
        self.text_explainer = TextExplainer(self.model, self.tokenizer)

        # Class names
        self.class_names = ["Normal", "Pneumonia", "Effusion", "Cardiomegaly", "Atelectasis"]

    def predict(
        self,
        image: Union[str, Image.Image, np.ndarray],
        clinical_notes: str,
        return_explanations: bool = True
    ) -> Dict:
        """
        Make prediction with explanations.

        Args:
            image: Path to image, PIL Image, or numpy array
            clinical_notes: Clinical text
            return_explanations: Whether to generate explanations

        Returns:
            Dictionary with predictions and explanations
        """
        # Process image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")

        pixel_values = self.image_processor(image, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.to(self.device)

        # Process text
        encoded = self.tokenizer(
            clinical_notes,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        # Predict
        with torch.no_grad():
            outputs = self.model(pixel_values, input_ids, attention_mask)
            logits = outputs["logits"]
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = torch.argmax(probs).item()

        result = {
            "prediction": self.class_names[pred_idx],
            "confidence": float(probs[pred_idx]),
            "probabilities": {
                name: float(prob) 
                for name, prob in zip(self.class_names, probs)
            }
        }

        # Generate explanations
        if return_explanations:
            # Grad-CAM
            heatmap = self.gradcam.generate_cam(
                pixel_values, input_ids, attention_mask, pred_idx
            )

            # Convert image to numpy for overlay
            image_np = np.array(image.resize((224, 224)))
            overlayed = visualize_gradcam(image_np, heatmap)

            result["gradcam_heatmap"] = heatmap
            result["gradcam_overlay"] = overlayed

            # Text importance
            word_importance = self.text_explainer.explain_text(
                clinical_notes, pixel_values, top_k=10
            )
            result["important_words"] = word_importance

        return result
