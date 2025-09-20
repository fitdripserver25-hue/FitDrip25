"""
Mock pipeline for Virtual Try-On
- Provides the same interface as the CP-VTON+ pipeline used by the backend
- Does not require torch or heavy ML dependencies
- Generates a simple composited preview image using PIL only
"""
from __future__ import annotations
from typing import Optional, Dict, Any
from PIL import Image, ImageOps, ImageFilter


class MockPipeline:
    def __init__(self, device: str = "cpu", model_dir: Optional[str] = None):
        self.device = device
        self.model_dir = model_dir
        self._loaded = False

    def load_models(
        self,
        gmm_checkpoint: Optional[str] = None,
        tom_checkpoint: Optional[str] = None,
        parser_checkpoint: Optional[str] = None,
    ) -> bool:
        # No-op for mock; pretend models are loaded
        self._loaded = True
        return True

    def validate_inputs(self, person_img: Image.Image, clothing_img: Image.Image) -> bool:
        try:
            return (
                isinstance(person_img, Image.Image)
                and isinstance(clothing_img, Image.Image)
                and person_img.size[0] > 10
                and person_img.size[1] > 10
                and clothing_img.size[0] > 10
                and clothing_img.size[1] > 10
            )
        except Exception:
            return False

    def _prepare_layers(self, person_img: Image.Image, clothing_img: Image.Image) -> Image.Image:
        # Ensure RGB
        base = person_img.convert("RGB")
        cloth = clothing_img.convert("RGBA")

        # Resize clothing to a fraction of person width for visibility
        target_width = max(64, base.width // 3)
        ratio = target_width / max(1, cloth.width)
        target_height = max(64, int(cloth.height * ratio))
        cloth_resized = cloth.resize((target_width, target_height), Image.LANCZOS)

        # Add a subtle drop shadow to simulate depth
        shadow = Image.new("RGBA", cloth_resized.size, (0, 0, 0, 0))
        blurred = cloth_resized.split()[-1].filter(ImageFilter.GaussianBlur(4))
        shadow = Image.new("RGBA", cloth_resized.size, (0, 0, 0, 100))
        shadow.putalpha(blurred)

        # Composite onto the base at a plausible torso region (upper third)
        composite = base.convert("RGBA")
        offset_x = (base.width - cloth_resized.width) // 2
        offset_y = max(10, base.height // 4)

        # Paste shadow slightly offset
        composite.alpha_composite(shadow, (offset_x + 6, offset_y + 8))
        # Paste clothing
        composite.alpha_composite(cloth_resized, (offset_x, offset_y))
        return composite.convert("RGB")

    def generate_tryon(self, person_img: Image.Image, clothing_img: Image.Image) -> Dict[str, Any]:
        if not self._loaded:
            return {
                "success": False,
                "error_type": "model_not_loaded",
                "error": "Mock models not loaded",
            }
        if not self.validate_inputs(person_img, clothing_img):
            return {
                "success": False,
                "error_type": "invalid_input",
                "error": "Invalid input images",
            }
        try:
            final_img = self._prepare_layers(person_img, clothing_img)
            # For mock, return the clothing image as the warped cloth for UI debugging
            warped_cloth = clothing_img.convert("RGB")
            parsing = None  # No parsing in mock
            return {
                "success": True,
                "result": final_img,
                "warped_cloth": warped_cloth,
                "parsing": parsing,
                "message": "Mock try-on generated",
            }
        except Exception as e:
            return {
                "success": False,
                "error_type": "inference_error",
                "error": str(e),
            }


def create_pipeline(device: str = "cpu", model_dir: Optional[str] = None) -> MockPipeline:
    return MockPipeline(device=device, model_dir=model_dir)