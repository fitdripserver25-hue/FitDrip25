import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import numpy as np
import cv2
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)

class CPVTONImagePreprocessor:
    """Image preprocessing utilities for CP-VTON+ pipeline"""
    
    def __init__(self, 
                 target_size: Tuple[int, int] = (512, 384),  # (height, width)
                 normalize: bool = True):
        """
        Initialize the image preprocessor
        
        Args:
            target_size: Target image size (height, width)
            normalize: Whether to normalize images to [-1, 1] range
        """
        self.target_size = target_size
        self.normalize = normalize
        
        # Standard ImageNet normalization for pre-trained models
        self.imagenet_mean = [0.485, 0.456, 0.406]
        self.imagenet_std = [0.229, 0.224, 0.225]
        
        # CP-VTON+ specific transforms
        # Note: torchvision Resize expects size as (H, W). Our target_size is (W, H), so reverse here.
        self.person_transform = transforms.Compose([
            transforms.Resize((self.target_size[1], self.target_size[0])),
            transforms.ToTensor(),
        ])
        
        self.clothing_transform = transforms.Compose([
            transforms.Resize((self.target_size[1], self.target_size[0])),
            transforms.ToTensor(),
        ])
        
        if normalize:
            # Add normalization to transforms
            normalize_transform = transforms.Normalize(
                mean=self.imagenet_mean,
                std=self.imagenet_std
            )
            self.person_transform.transforms.append(normalize_transform)
            self.clothing_transform.transforms.append(normalize_transform)
    
    def preprocess_person_image(self, image: Union[Image.Image, np.ndarray, str]) -> torch.Tensor:
        """
        Preprocess person image for CP-VTON+ pipeline
        
        Args:
            image: Input image (PIL Image, numpy array, or file path)
            
        Returns:
            Preprocessed tensor of shape (1, 3, H, W)
        """
        try:
            # Convert to PIL Image if needed
            pil_image = self._to_pil_image(image)
            
            # Ensure RGB format
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Apply person-specific preprocessing
            pil_image = self._preprocess_person_specific(pil_image)
            
            # Apply transforms
            tensor = self.person_transform(pil_image)
            
            # Return CHW tensor (no batch dimension)
            return tensor
            
        except Exception as e:
            logger.error(f"Person image preprocessing failed: {e}")
            raise ValueError(f"Failed to preprocess person image: {e}")
    
    def preprocess_clothing_image(self, image: Union[Image.Image, np.ndarray, str]) -> torch.Tensor:
        """
        Preprocess clothing image for CP-VTON+ pipeline
        
        Args:
            image: Input image (PIL Image, numpy array, or file path)
            
        Returns:
            Preprocessed tensor of shape (1, 3, H, W)
        """
        try:
            # Convert to PIL Image if needed
            pil_image = self._to_pil_image(image)
            
            # Ensure RGB format
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Apply clothing-specific preprocessing
            pil_image = self._preprocess_clothing_specific(pil_image)
            
            # Apply transforms
            tensor = self.clothing_transform(pil_image)
            
            # Return CHW tensor (no batch dimension)
            return tensor
            
        except Exception as e:
            logger.error(f"Clothing image preprocessing failed: {e}")
            raise ValueError(f"Failed to preprocess clothing image: {e}")
    
    def _to_pil_image(self, image: Union[Image.Image, np.ndarray, str]) -> Image.Image:
        """Convert various image formats to PIL Image"""
        if isinstance(image, str):
            # File path
            return Image.open(image)
        elif isinstance(image, np.ndarray):
            # Numpy array
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            return Image.fromarray(image)
        elif isinstance(image, Image.Image):
            # Already PIL Image
            return image
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
    
    def _preprocess_person_specific(self, image: Image.Image) -> Image.Image:
        """
        Apply person-specific preprocessing
        
        Args:
            image: PIL Image of person
            
        Returns:
            Preprocessed PIL Image
        """
        # Ensure proper aspect ratio for person images
        # CP-VTON+ expects person images to be roughly 4:3 aspect ratio
        
        # Get current dimensions
        width, height = image.size
        target_width, target_height = self.target_size[1], self.target_size[0]
        
        # Calculate aspect ratios
        current_ratio = width / height
        target_ratio = target_width / target_height
        
        if abs(current_ratio - target_ratio) > 0.1:  # Significant aspect ratio difference
            # Pad image to match target aspect ratio
            if current_ratio > target_ratio:
                # Image is too wide, pad height
                new_height = int(width / target_ratio)
                padding = (new_height - height) // 2
                image = ImageOps.expand(image, (0, padding, 0, padding), fill=(255, 255, 255))
            else:
                # Image is too tall, pad width
                new_width = int(height * target_ratio)
                padding = (new_width - width) // 2
                image = ImageOps.expand(image, (padding, 0, padding, 0), fill=(255, 255, 255))
        
        return image
    
    def _preprocess_clothing_specific(self, image: Image.Image) -> Image.Image:
        """
        Apply clothing-specific preprocessing
        
        Args:
            image: PIL Image of clothing
            
        Returns:
            Preprocessed PIL Image
        """
        # Remove background if clothing has transparent/white background
        # This helps with better clothing segmentation
        
        # Convert to RGBA to handle transparency
        if image.mode != 'RGBA':
            # Check if image has mostly white background
            img_array = np.array(image)
            
            # Simple white background detection
            white_pixels = np.sum((img_array > 240).all(axis=2))
            total_pixels = img_array.shape[0] * img_array.shape[1]
            
            if white_pixels / total_pixels > 0.3:  # More than 30% white pixels
                # Create alpha channel for white pixels
                alpha = np.where((img_array > 240).all(axis=2), 0, 255)
                img_rgba = np.dstack([img_array, alpha])
                image = Image.fromarray(img_rgba.astype(np.uint8), 'RGBA')
        
        # Convert back to RGB with white background
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])  # Use alpha channel as mask
            image = background
        
        return image
    
    def postprocess_result(self, tensor: torch.Tensor) -> Image.Image:
        """
        Convert result tensor back to PIL Image
        
        Args:
            tensor: Output tensor from model (1, 3, H, W) or (3, H, W)
            
        Returns:
            PIL Image
        """
        try:
            # Remove batch dimension if present
            if tensor.dim() == 4:
                tensor = tensor.squeeze(0)
            
            # Move to CPU and convert to numpy
            tensor = tensor.cpu().detach()
            
            # Denormalize if normalized
            if self.normalize:
                # Denormalize from ImageNet normalization
                mean = torch.tensor(self.imagenet_mean).view(3, 1, 1)
                std = torch.tensor(self.imagenet_std).view(3, 1, 1)
                tensor = tensor * std + mean
            
            # Clamp to [0, 1] range
            tensor = torch.clamp(tensor, 0, 1)
            
            # Convert to numpy and scale to [0, 255]
            numpy_image = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(numpy_image)
            
            return pil_image
            
        except Exception as e:
            logger.error(f"Result postprocessing failed: {e}")
            raise ValueError(f"Failed to postprocess result: {e}")
    
    def create_clothing_mask(self, clothing_image: Image.Image) -> torch.Tensor:
        """
        Create a binary mask for clothing item
        
        Args:
            clothing_image: PIL Image of clothing
            
        Returns:
            Binary mask tensor (1, 1, H, W)
        """
        try:
            # Convert to grayscale
            gray = clothing_image.convert('L')
            
            # Apply threshold to create binary mask
            # Assume clothing is darker than background
            threshold = 240
            mask_array = np.array(gray) < threshold
            
            # Convert to tensor
            mask_tensor = torch.from_numpy(mask_array.astype(np.float32))
            
            # Resize to target size
            mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
            mask_tensor = F.interpolate(
                mask_tensor, 
                size=self.target_size, 
                mode='nearest'
            )
            
            return mask_tensor
            
        except Exception as e:
            logger.error(f"Clothing mask creation failed: {e}")
            raise ValueError(f"Failed to create clothing mask: {e}")
    
    def validate_image_size(self, image: Union[Image.Image, torch.Tensor]) -> bool:
        """
        Validate if image has the expected size
        
        Args:
            image: PIL Image or tensor to validate
            
        Returns:
            True if size is correct, False otherwise
        """
        if isinstance(image, Image.Image):
            width, height = image.size
            return (height, width) == self.target_size
        elif isinstance(image, torch.Tensor):
            if image.dim() == 4:  # (B, C, H, W)
                return image.shape[-2:] == self.target_size
            elif image.dim() == 3:  # (C, H, W)
                return image.shape[-2:] == self.target_size
        return False


# Utility functions for common preprocessing tasks
def resize_and_pad(image: Image.Image, target_size: Tuple[int, int], 
                   fill_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """
    Resize image while maintaining aspect ratio and pad to target size
    
    Args:
        image: Input PIL Image
        target_size: Target size (height, width)
        fill_color: Color for padding (R, G, B)
        
    Returns:
        Resized and padded PIL Image
    """
    target_height, target_width = target_size
    
    # Calculate scaling factor to fit within target size
    width_ratio = target_width / image.width
    height_ratio = target_height / image.height
    scale_factor = min(width_ratio, height_ratio)
    
    # Resize image
    new_width = int(image.width * scale_factor)
    new_height = int(image.height * scale_factor)
    resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Create new image with target size and fill color
    padded_image = Image.new('RGB', (target_width, target_height), fill_color)
    
    # Paste resized image in center
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    padded_image.paste(resized_image, (paste_x, paste_y))
    
    return padded_image


def create_preprocessor(config: Optional[dict] = None) -> CPVTONImagePreprocessor:
    """
    Factory function to create image preprocessor with configuration
    
    Args:
        config: Configuration dictionary with preprocessing parameters
        
    Returns:
        Configured CPVTONImagePreprocessor instance
    """
    if config is None:
        config = {}
    
    target_size = config.get('target_size', (512, 384))
    normalize = config.get('normalize', True)
    
    return CPVTONImagePreprocessor(
        target_size=target_size,
        normalize=normalize
    )