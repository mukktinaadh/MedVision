"""Clinical BERT encoder for medical text."""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Dict


class TextEncoder(nn.Module):
    """ClinicalBERT encoder for clinical notes."""

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.1
    ):
        super().__init__()

        # Load BERT model
        if pretrained:
            self.bert = AutoModel.from_pretrained(model_name)
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name)
            self.bert = AutoModel.from_config(config)

        self.hidden_size = self.bert.config.hidden_size  # 768

        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.bert.parameters():
                param.requires_grad = False

        # Additional layers
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through text encoder.

        Args:
            input_ids: (batch_size, seq_len) tensor
            attention_mask: (batch_size, seq_len) tensor
            output_attentions: Whether to output attention weights

        Returns:
            text_features: (batch_size, hidden_size) tensor
        """
        # Pass through BERT
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions
        )

        # Get CLS token representation
        pooled_output = outputs.pooler_output  # (B, 768)

        # Apply additional layers
        pooled_output = self.layer_norm(pooled_output)
        pooled_output = self.dropout(pooled_output)

        return pooled_output

    def get_attention_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Get attention weights from all layers."""
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )
        return outputs.attentions  # Tuple of (B, num_heads, seq_len, seq_len)


def get_tokenizer(model_name: str = "emilyalsentzer/Bio_ClinicalBERT"):
    """Get tokenizer for ClinicalBERT."""
    return AutoTokenizer.from_pretrained(model_name)
