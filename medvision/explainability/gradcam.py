"""Grad-CAM implementation for Vision Transformers."""
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from typing import Optional, Tuple


class GradCAM:
    """Gradient-weighted Class Activation Mapping for ViT."""
    
    def __init__(self, model, target_layer=None):
        """
        Args:
            model: The multimodal model
            target_layer: Layer to compute gradients (default: last ViT layer)
        """
        self.model = model
        self.target_layer = target_layer or model.vision_encoder.vit.encoder.layer[-1]
        
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        """Hook to save forward pass activations."""
        if isinstance(output, tuple):
            output = output[0]
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients."""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            pixel_values: (1, 3, 224, 224)
            input_ids: (1, seq_len)
            attention_mask: (1, seq_len)
            target_class: Target class index (None = predicted class)
            
        Returns:
            heatmap: (H, W) numpy array normalized to [0, 1]
        """
        self.model.eval()
        
        # Forward pass
        outputs = self.model(pixel_values, input_ids, attention_mask)
        logits = outputs["logits"]
        
        # Get target class
        if target_class is None:
            target_class = torch.argmax(logits, dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass
        class_loss = logits[0, target_class]
        class_loss.backward()
        
        # Get gradients and activations
        gradients = self.gradients  # (B, num_patches, hidden_dim)
        activations = self.activations  # (B, num_patches, hidden_dim)
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=[0, 2])  # (num_patches,)
        
        # Weighted sum of activations
        cam = torch.zeros(activations.shape[1], dtype=activations.dtype, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[0, :, i]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # FIXED: Remove CLS token (first token) before reshaping
        # ViT has 197 tokens: 1 CLS + 196 image patches (14x14)
        cam = cam[1:]  # Remove CLS token, now we have 196 patches
        
        # Reshape to 2D grid (14x14 for 224x224 image with patch size 16)
        patch_size = int(np.sqrt(cam.shape[0]))  # Should be 14
        cam = cam.reshape(patch_size, patch_size)
        
        # Normalize
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def __del__(self):
        """Remove hooks."""
        self.forward_hook.remove()
        self.backward_hook.remove()


def visualize_gradcam(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original image.
    
    Args:
        original_image: (H, W, 3) RGB image
        heatmap: (h, w) normalized heatmap
        alpha: Overlay transparency
        colormap: OpenCV colormap
        
    Returns:
        overlayed: (H, W, 3) image with heatmap overlay
    """
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(
        (heatmap_resized * 255).astype(np.uint8),
        colormap
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Blend with original image
    overlayed = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return overlayed
