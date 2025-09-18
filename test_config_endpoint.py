#!/usr/bin/env python3
"""
Test script to verify the photobook service configuration endpoint works
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    # Test individual components first
    print("Testing individual components...")
    
    from saliency_image_crop import SaliencyCropper
    print("✓ SaliencyCropper import successful")
    
    cropper = SaliencyCropper()
    print("✓ SaliencyCropper instantiation successful")
    
    from TreeMap_collage_creation import TreemapCollageGenerator
    print("✓ TreemapCollageGenerator import successful")
    
    # Test TreemapCollageGenerator with saliency enabled (the problematic case)
    generator = TreemapCollageGenerator(
        canvas_width=1200,
        canvas_height=1600,
        spacing=4,
        border_size=2,
        enable_saliency_crop=True
    )
    print("✓ TreemapCollageGenerator with saliency enabled successful")
    
    # Test the configuration update scenario
    print("\nTesting configuration update scenario...")
    
    # This simulates what happens in the /config endpoint
    class MockConfig:
        enable_saliency_crop = True
    
    config = MockConfig()
    
    # This is the exact line that was failing
    test_generator = TreemapCollageGenerator(
        canvas_width=1200,
        canvas_height=1600,
        spacing=4,
        border_size=2,
        enable_saliency_crop=config.enable_saliency_crop
    )
    print("✓ Configuration update simulation successful")
    
    print("\n🎉 All tests passed! The configuration endpoint should now work without errors.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)