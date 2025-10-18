"""Multimodal fusion model combining vision and text."""
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from medvision.models.vision_encoder import VisionEncoder
from medvision.models.text_encoder import TextEncoder


class MultimodalFusionModel(nn.Module):
    """Multimodal model with cross-attention fusion."""

    def __init__(
        self,
        vision_encoder: Optional[VisionEncoder] = None,
        text_encoder: Optional[TextEncoder] = None,
        num_classes: int = 5,
        hidden_dim: int = 768,
        fusion_type: str = "cross_attention",  # "cross_attention" or "concat"
        dropout: float = 0.3
    ):
        super().__init__()

        # Initialize encoders
        self.vision_encoder = vision_encoder or VisionEncoder()
        self.text_encoder = text_encoder or TextEncoder()

        self.hidden_dim = hidden_dim
        self.fusion_type = fusion_type
        self.num_classes = num_classes

        # Cross-attention fusion
        if fusion_type == "cross_attention":
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
            fusion_input_dim = hidden_dim * 2
        else:
            # Simple concatenation
            fusion_input_dim = hidden_dim * 2

        # Fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            pixel_values: (B, 3, 224, 224)
            input_ids: (B, seq_len)
            attention_mask: (B, seq_len)
            return_features: Whether to return intermediate features

        Returns:
            Dictionary with logits and optionally features
        """
        # Extract features
        image_features = self.vision_encoder(pixel_values)  # (B, 768)
        text_features = self.text_encoder(input_ids, attention_mask)  # (B, 768)

        # Fusion
        if self.fusion_type == "cross_attention":
            # Reshape for attention
            image_feat = image_features.unsqueeze(1)  # (B, 1, 768)
            text_feat = text_features.unsqueeze(1)  # (B, 1, 768)

            # Cross-attention: image attends to text
            attended_image, attn_weights = self.cross_attention(
                query=image_feat,
                key=text_feat,
                value=text_feat
            )

            # Concatenate
            fused = torch.cat([
                attended_image.squeeze(1),
                text_features
            ], dim=1)  # (B, 1536)
        else:
            # Simple concatenation
            fused = torch.cat([image_features, text_features], dim=1)

        # Pass through fusion MLP
        fused_features = self.fusion_mlp(fused)  # (B, 384)

        # Classification
        logits = self.classifier(fused_features)  # (B, num_classes)

        output = {"logits": logits}

        if return_features:
            output.update({
                "image_features": image_features,
                "text_features": text_features,
                "fused_features": fused_features
            })

        return output

    def predict(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Make predictions with probabilities.

        Returns:
            Dictionary with predictions, probabilities, and confidence
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(pixel_values, input_ids, attention_mask)
            logits = outputs["logits"]
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            confidence = torch.max(probs, dim=1)[0]

        return {
            "predictions": preds,
            "probabilities": probs,
            "confidence": confidence,
            "logits": logits
        }


def create_model(
    num_classes: int = 5,
    pretrained: bool = True,
    device: str = "cpu"
) -> MultimodalFusionModel:
    """Factory function to create model."""
    model = MultimodalFusionModel(num_classes=num_classes)
    model = model.to(device)
    return model
