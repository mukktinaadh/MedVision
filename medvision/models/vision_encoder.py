"""Vision Transformer encoder for chest X-rays."""
import torch
import torch.nn as nn
from transformers import ViTModel, ViTImageProcessor
from typing import Optional, Tuple


class VisionEncoder(nn.Module):
    """Vision Transformer encoder for medical images."""

    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.1
    ):
        super().__init__()

        # Load ViT model
        if pretrained:
            self.vit = ViTModel.from_pretrained(model_name)
        else:
            from transformers import ViTConfig
            config = ViTConfig.from_pretrained(model_name)
            self.vit = ViTModel(config)

        self.hidden_size = self.vit.config.hidden_size  # 768 for base

        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.vit.parameters():
                param.requires_grad = False

        # Additional layers
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.hidden_size)

        # For Grad-CAM
        self.gradients = None
        self.activations = None

    def save_gradient(self, grad):
        """Hook to save gradients for Grad-CAM."""
        self.gradients = grad

    def forward(
        self, 
        pixel_values: torch.Tensor,
        output_attentions: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through vision encoder.

        Args:
            pixel_values: (batch_size, 3, 224, 224) tensor
            output_attentions: Whether to output attention weights

        Returns:
            image_features: (batch_size, hidden_size) tensor
        """
        # Pass through ViT
        outputs = self.vit(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=True
        )

        # Get CLS token representation (first token)
        sequence_output = outputs.last_hidden_state  # (B, 197, 768)
        cls_output = sequence_output[:, 0]  # (B, 768)

        # Save activations for Grad-CAM
        if sequence_output.requires_grad:
            self.activations = sequence_output
            sequence_output.register_hook(self.save_gradient)

        # Apply additional layers
        cls_output = self.layer_norm(cls_output)
        cls_output = self.dropout(cls_output)

        return cls_output

    def get_attention_maps(
        self, 
        pixel_values: torch.Tensor
    ) -> torch.Tensor:
        """Get attention maps from all layers."""
        outputs = self.vit(
            pixel_values=pixel_values,
            output_attentions=True
        )
        return outputs.attentions  # Tuple of (B, num_heads, seq_len, seq_len)


# Image processor for preprocessing
def get_image_processor(model_name: str = "google/vit-base-patch16-224"):
    """Get image processor for ViT."""
    return ViTImageProcessor.from_pretrained(model_name)
