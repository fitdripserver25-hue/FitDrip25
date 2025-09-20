import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
import logging
from pathlib import Path
from typing import Tuple, Optional
from utils.image_preprocessing import CPVTONImagePreprocessor
from utils.model_manager import get_model_manager

from .cpvton_models import CPVTONPlus
from .human_parser import create_human_parser

logger = logging.getLogger(__name__)

class CPVTONPipeline:
    """Complete CP-VTON+ pipeline for virtual try-on"""
    
    def __init__(self, device='cuda', model_dir='./checkpoints'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        # Get model manager instance
        self.model_manager = get_model_manager()
        
        # Initialize models
        self.cpvton_model = None
        self.human_parser = None
        
        # Initialize image preprocessor
        self.preprocessor = CPVTONImagePreprocessor(
            target_size=(512, 384),  # Standard CP-VTON+ size
            normalize=True
        )
        
        logger.info(f"Initialized CP-VTON+ pipeline on device: {self.device}")
        
    def load_models(self, gmm_checkpoint=None, tom_checkpoint=None, parser_checkpoint=None):
        """Load all required models using model manager"""
        try:
            # Register and load CP-VTON+ model
            cpvton_config = {
                'model_class': CPVTONPlus,
                'model_args': {'use_cuda': self.device.type == 'cuda'},
                'checkpoint_paths': {
                    'gmm': gmm_checkpoint,
                    'tom': tom_checkpoint
                } if gmm_checkpoint and tom_checkpoint else None,
                'device': self.device
            }
            
            self.model_manager.register_model('cpvton_plus', cpvton_config)
            self.cpvton_model = self.model_manager.load_model('cpvton_plus')
            
            if gmm_checkpoint and tom_checkpoint:
                logger.info("Loaded pre-trained CP-VTON+ weights via model manager")
            else:
                logger.warning("No pre-trained weights provided, using random initialization")
            
            # Register and load human parser
            if parser_checkpoint:
                parser_config = {
                    'model_class': create_human_parser,
                    'model_args': {
                        'checkpoint_path': parser_checkpoint,
                        'device': self.device
                    },
                    'device': self.device
                }
                
                self.model_manager.register_model('human_parser', parser_config)
                self.human_parser = self.model_manager.load_model('human_parser')
            else:
                # Fallback to direct loading without checkpoint
                self.human_parser = create_human_parser(
                    checkpoint_path=None,
                    device=self.device
                )
            
            logger.info(f"Models loaded successfully on {self.device}")
            logger.info(f"Model manager cache status: {self.model_manager.get_cache_info()}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            return False
    
    def preprocess_images(self, person_image: Image.Image, clothing_image: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Preprocess person and clothing images
        
        Args:
            person_image: PIL Image of person
            clothing_image: PIL Image of clothing
            
        Returns:
            Tuple of preprocessed tensors (person_tensor, clothing_tensor)
        """
        try:
            # Use the new preprocessor
            person_tensor = self.preprocessor.preprocess_person_image(person_image).to(self.device)
            clothing_tensor = self.preprocessor.preprocess_clothing_image(clothing_image).to(self.device)
            
            return person_tensor, clothing_tensor
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            raise
    
    def preprocess_person_image(self, image: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Preprocess person image and generate human parsing with error handling"""
        try:
            # Validate input image
            if image is None:
                raise ValueError("Person image is None")
            if not isinstance(image, Image.Image):
                raise TypeError(f"Expected PIL Image, got {type(image)}")
            
            # Use the preprocessor for person image
            person_tensor = self.preprocessor.preprocess_person_image(image)
            
            # Validate tensor shape
            if person_tensor.dim() != 3 or person_tensor.size(0) != 3:
                raise ValueError(f"Invalid person tensor shape: {person_tensor.shape}")
            
            # Generate human parsing
            try:
                with torch.no_grad():
                    parsing = self.human_parser(person_tensor.unsqueeze(0))
            except Exception as e:
                logger.error(f"Human parsing failed: {e}")
                raise RuntimeError(f"Human parsing model failed: {str(e)}")
                
            # Convert parsing to the expected format
            if parsing.dim() == 4:  # [B, C, H, W]
                parsing = torch.argmax(parsing, dim=1, keepdim=True).float()
            
            # Validate parsing output
            if parsing.dim() != 4:
                raise ValueError(f"Invalid parsing output shape: {parsing.shape}")
            
            return person_tensor, parsing.squeeze(0)
            
        except Exception as e:
            logger.error(f"Person image preprocessing failed: {e}")
            raise
    
    def preprocess_clothing_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess clothing image with error handling"""
        try:
            # Validate input image
            if image is None:
                raise ValueError("Clothing image is None")
            if not isinstance(image, Image.Image):
                raise TypeError(f"Expected PIL Image, got {type(image)}")
            
            # Use the preprocessor for clothing image
            cloth_tensor = self.preprocessor.preprocess_clothing_image(image)
            
            # Validate tensor shape
            if cloth_tensor.dim() != 3 or cloth_tensor.size(0) != 3:
                raise ValueError(f"Invalid clothing tensor shape: {cloth_tensor.shape}")
            
            # Create clothing mask (simple approach - in practice you'd use a clothing segmentation model)
            # For now, we'll create a simple mask based on non-white pixels
            try:
                cloth_mask = self.create_clothing_mask(cloth_tensor.unsqueeze(0))
            except Exception as e:
                raise RuntimeError(f"Failed to create clothing mask: {str(e)}")
            
            # Combine cloth and mask
            try:
                cloth_input = torch.cat([cloth_tensor.unsqueeze(0), cloth_mask], dim=1)
            except Exception as e:
                raise RuntimeError(f"Failed to combine cloth tensor and mask: {str(e)}")
            
            return cloth_input.squeeze(0)
            
        except Exception as e:
            logger.error(f"Clothing image preprocessing failed: {e}")
            raise
    
    def create_clothing_mask(self, cloth_tensor: torch.Tensor) -> torch.Tensor:
        """Create a simple clothing mask"""
        # Convert to grayscale and create mask based on non-white pixels
        gray = torch.mean(cloth_tensor, dim=1, keepdim=True)
        mask = (gray < 0.9).float()  # Assuming white background
        
        # Apply morphological operations to clean up the mask
        mask_np = mask.squeeze().cpu().numpy()
        kernel = np.ones((3, 3), np.uint8)
        mask_np = cv2.morphologyEx(mask_np, cv2.MORPH_CLOSE, kernel)
        mask_np = cv2.morphologyEx(mask_np, cv2.MORPH_OPEN, kernel)
        
        mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(self.device)
        return mask
    
    def postprocess_result(self, result_tensor: torch.Tensor) -> Image.Image:
        """Convert result tensor back to PIL Image"""
        # Use the preprocessor's postprocessing method
        return self.preprocessor.postprocess_result(result_tensor)
    
    def generate_tryon(self, person_image: Image.Image, clothing_image: Image.Image) -> dict:
        """Generate virtual try-on result with comprehensive error handling"""
        try:
            # Validate models are loaded
            if self.cpvton_model is None or self.human_parser is None:
                logger.error("Models not loaded")
                return {
                    'success': False,
                    'error': 'Models not loaded. Please ensure models are properly initialized.',
                    'error_type': 'model_not_loaded'
                }
            
            # Validate inputs
            if not self.validate_inputs(person_image, clothing_image):
                logger.error("Input validation failed")
                return {
                    'success': False,
                    'error': 'Invalid input images. Please check image format and size.',
                    'error_type': 'invalid_input'
                }
            
            # Preprocess inputs with error handling
            try:
                person_rep, parsing = self.preprocess_person_image(person_image)
                cloth_input = self.preprocess_clothing_image(clothing_image)
                logger.info("Image preprocessing completed successfully")
            except Exception as e:
                logger.error(f"Preprocessing failed: {e}")
                return {
                    'success': False,
                    'error': f'Image preprocessing failed: {str(e)}',
                    'error_type': 'preprocessing_error'
                }
            
            # Run inference with error handling
            try:
                with torch.no_grad():
                    result, warped_cloth, grid = self.cpvton_model(person_rep, cloth_input)
                logger.info("Model inference completed successfully")
            except torch.cuda.OutOfMemoryError as e:
                logger.error(f"CUDA out of memory: {e}")
                return {
                    'success': False,
                    'error': 'GPU memory insufficient. Try with smaller images or use CPU.',
                    'error_type': 'cuda_oom'
                }
            except RuntimeError as e:
                logger.error(f"Model inference failed: {e}")
                return {
                    'success': False,
                    'error': f'Model inference failed: {str(e)}',
                    'error_type': 'inference_error'
                }
            except Exception as e:
                logger.error(f"Unexpected inference error: {e}")
                return {
                    'success': False,
                    'error': f'Unexpected error during inference: {str(e)}',
                    'error_type': 'unexpected_error'
                }
            
            # Postprocess results with error handling
            try:
                final_result = self.postprocess_result(result)
                warped_cloth_img = self.postprocess_result(warped_cloth)
                logger.info("Postprocessing completed successfully")
            except Exception as e:
                logger.error(f"Postprocessing failed: {e}")
                return {
                    'success': False,
                    'error': f'Result postprocessing failed: {str(e)}',
                    'error_type': 'postprocessing_error'
                }
            
            return {
                'success': True,
                'result': final_result,
                'warped_cloth': warped_cloth_img,
                'parsing': parsing.squeeze(0).cpu().numpy(),
                'message': 'Virtual try-on completed successfully'
            }
            
        except Exception as e:
            logger.error(f"Unexpected error during virtual try-on: {e}")
            return {
                'success': False,
                'error': f'Unexpected error during virtual try-on: {str(e)}',
                'error_type': 'unexpected_error'
            }
    
    def download_pretrained_weights(self):
        """Download pre-trained weights (placeholder - implement actual download logic)"""
        # This would download weights from the official CP-VTON+ repository
        # For now, we'll create placeholder paths
        
        weights_info = {
            'gmm_checkpoint': self.model_dir / 'gmm_final.pth',
            'tom_checkpoint': self.model_dir / 'tom_final.pth',
            'parser_checkpoint': self.model_dir / 'lip_final.pth'
        }
        
        # TODO: Implement actual download logic
        logger.info("Pre-trained weights download not implemented yet.")
        logger.info("Please manually download weights from:")
        logger.info("- GMM: https://github.com/minar09/cp-vton-plus/releases")
        logger.info("- TOM: https://github.com/minar09/cp-vton-plus/releases")
        logger.info("- Human Parser: LIP dataset pre-trained weights")
        
        return weights_info
    
    def validate_inputs(self, person_image: Image.Image, clothing_image: Image.Image) -> bool:
        """Validate input images"""
        try:
            # Check image formats
            if not isinstance(person_image, Image.Image) or not isinstance(clothing_image, Image.Image):
                return False
            
            # Check image sizes (should be reasonable)
            if person_image.size[0] < 100 or person_image.size[1] < 100:
                return False
            
            if clothing_image.size[0] < 50 or clothing_image.size[1] < 50:
                return False
            
            return True
            
        except Exception:
            return False

def create_pipeline(device='cuda', model_dir='./checkpoints') -> CPVTONPipeline:
    """Factory function to create CP-VTON+ pipeline"""
    return CPVTONPipeline(device=device, model_dir=model_dir)