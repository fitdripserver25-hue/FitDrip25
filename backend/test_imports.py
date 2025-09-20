#!/usr/bin/env python3
"""Test script to verify all imports work correctly"""

try:
    print("Testing basic imports...")
    import torch
    print(f"✓ PyTorch {torch.__version__} imported successfully")
    
    from utils.model_manager import get_model_manager, cleanup_model_manager
    print("✓ Model manager imports successful")
    
    from utils.image_preprocessing import CPVTONImagePreprocessor
    print("✓ Image preprocessing imports successful")
    
    from models.cpvton_pipeline import create_pipeline
    print("✓ CP-VTON pipeline imports successful")
    
    print("\n✅ All imports successful! Server should start correctly.")
    
except ImportError as e:
    print(f"❌ Import error: {e}")
except Exception as e:
    print(f"❌ Unexpected error: {e}")