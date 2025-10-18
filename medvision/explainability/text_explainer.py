"""Text explainability with attention and SHAP."""
import torch
import numpy as np
from typing import List, Dict, Tuple


class TextExplainer:
    """Explain model predictions on clinical text."""

    def __init__(self, model, tokenizer):
        """
        Args:
            model: Multimodal model
            tokenizer: Text tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer

    def get_attention_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        aggregate_method: str = "mean"
    ) -> np.ndarray:
        """
        Get attention weights for input tokens.

        Args:
            input_ids: (1, seq_len)
            attention_mask: (1, seq_len)
            aggregate_method: How to aggregate multi-head attention

        Returns:
            attention_scores: (seq_len,) importance score per token
        """
        self.model.eval()

        # Get attention weights from text encoder
        with torch.no_grad():
            attentions = self.model.text_encoder.get_attention_weights(
                input_ids, attention_mask
            )

        # attentions is tuple of (B, num_heads, seq_len, seq_len) for each layer
        # Take last layer, average over heads, look at CLS token attention
        last_layer_attn = attentions[-1]  # (1, 12, seq_len, seq_len)

        # Get attention from CLS token to all other tokens
        cls_attention = last_layer_attn[0, :, 0, :]  # (12, seq_len)

        # Average over heads
        if aggregate_method == "mean":
            attention_scores = cls_attention.mean(dim=0)  # (seq_len,)
        elif aggregate_method == "max":
            attention_scores = cls_attention.max(dim=0)[0]
        else:
            attention_scores = cls_attention[0]  # First head only

        return attention_scores.cpu().numpy()

    def explain_text(
        self,
        text: str,
        pixel_values: torch.Tensor,
        top_k: int = 10
    ) -> List[Dict[str, any]]:
        """
        Explain which words in text are most important.

        Args:
            text: Clinical notes
            pixel_values: Image tensor (for full model context)
            top_k: Number of top important words to return

        Returns:
            List of {word, importance, position} dictionaries
        """
        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        # Get attention weights
        attention_scores = self.get_attention_weights(input_ids, attention_mask)

        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])

        # Filter out padding and special tokens
        word_importance = []
        for i, (token, score) in enumerate(zip(tokens, attention_scores)):
            if token not in ["[PAD]", "[CLS]", "[SEP]"] and attention_mask[0, i] == 1:
                word_importance.append({
                    "token": token,
                    "importance": float(score),
                    "position": i
                })

        # Sort by importance
        word_importance = sorted(word_importance, key=lambda x: x["importance"], reverse=True)

        return word_importance[:top_k]

    def get_word_attributions(
        self,
        text: str,
        pixel_values: torch.Tensor
    ) -> Dict[str, float]:
        """
        Get attribution score for each word using gradient-based method.

        Returns:
            Dictionary mapping words to importance scores
        """
        self.model.eval()

        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])

        # Get embeddings
        embeddings = self.model.text_encoder.bert.embeddings.word_embeddings(input_ids)
        embeddings.requires_grad = True

        # Forward with embeddings
        outputs = self.model.text_encoder.bert(
            inputs_embeds=embeddings,
            attention_mask=attention_mask
        )
        text_features = outputs.pooler_output

        # Get image features
        with torch.no_grad():
            image_features = self.model.vision_encoder(pixel_values)

        # Compute loss (using L2 norm as proxy for importance)
        loss = torch.norm(text_features)
        loss.backward()

        # Get gradients
        gradients = embeddings.grad  # (1, seq_len, hidden_dim)

        # Compute attribution as gradient * embedding
        attributions = (gradients * embeddings).sum(dim=-1)  # (1, seq_len)
        attributions = attributions[0].abs().detach().cpu().numpy()

        # Map to words
        word_scores = {}
        for i, (token, score) in enumerate(zip(tokens, attributions)):
            if token not in ["[PAD]", "[CLS]", "[SEP]"] and attention_mask[0, i] == 1:
                # Clean token (remove ##)
                clean_token = token.replace("##", "")
                word_scores[clean_token] = float(score)

        return word_scores
