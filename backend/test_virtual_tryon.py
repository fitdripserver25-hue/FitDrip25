#!/usr/bin/env python3
"""
Test script for Virtual Try-On API endpoint
Tests the /virtual-tryon endpoint with sample images
"""
import requests
import base64
from PIL import Image
import io
import os

def create_test_image(color, size=(256, 256), text="TEST"):
    """Create a simple test image with given color and text"""
    img = Image.new('RGB', size, color=color)
    return img

def image_to_bytes(img):
    """Convert PIL Image to bytes"""
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG')
    return buffer.getvalue()

def test_virtual_tryon():
    """Test the virtual try-on endpoint"""
    base_url = "http://localhost:8000"
    
    # Test health endpoint first
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health", timeout=10)
        print(f"Health check: {response.status_code} - {response.json()}")
    except Exception as e:
        print(f"Health check failed: {e}")
        return False
    
    # Create test images
    print("Creating test images...")
    person_img = create_test_image('lightblue', (256, 384), "PERSON")
    clothing_img = create_test_image('red', (128, 128), "SHIRT")
    
    person_bytes = image_to_bytes(person_img)
    clothing_bytes = image_to_bytes(clothing_img)
    
    # Test virtual try-on endpoint
    print("Testing virtual try-on endpoint...")
    try:
        files = {
            'user_image': ('person.jpg', person_bytes, 'image/jpeg'),
            'clothing_image': ('clothing.jpg', clothing_bytes, 'image/jpeg')
        }
        
        response = requests.post(f"{base_url}/virtual-tryon", files=files, timeout=30)
        print(f"Try-on response: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Success: {result.get('success')}")
            print(f"Message: {result.get('message')}")
            print(f"Model version: {result.get('model_version')}")
            print(f"Device: {result.get('device')}")
            
            # Check if result image is present
            if result.get('result_image'):
                print(f"Result image size: {len(result['result_image'])} characters (base64)")
                
                # Optionally save the result image
                try:
                    result_data = base64.b64decode(result['result_image'])
                    result_img = Image.open(io.BytesIO(result_data))
                    result_img.save('test_result.jpg')
                    print("Saved result image as 'test_result.jpg'")
                except Exception as e:
                    print(f"Failed to save result image: {e}")
            
            return True
        else:
            print(f"Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"Try-on test failed: {e}")
        return False

if __name__ == "__main__":
    print("=== Virtual Try-On API Test ===")
    success = test_virtual_tryon()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")