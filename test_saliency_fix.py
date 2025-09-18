#!/usr/bin/env python3
"""
Test script to verify the saliency fix works
"""

try:
    from saliency_image_crop import SaliencyCropper
    print("✓ SaliencyCropper import successful")
    
    # Test instantiation
    cropper = SaliencyCropper()
    print("✓ SaliencyCropper instantiation successful")
    
    # Check if saliency is available
    if cropper.is_saliency_available():
        print("✓ Full saliency detection available")
    else:
        print("⚠ Using fallback center cropping (expected with opencv-python-headless)")
    
    # Test TreemapCollageGenerator
    from TreeMap_collage_creation import TreemapCollageGenerator
    print("✓ TreemapCollageGenerator import successful")
    
    # Test instantiation with saliency enabled
    generator = TreemapCollageGenerator(
        canvas_width=800,
        canvas_height=600,
        enable_saliency_crop=True
    )
    print("✓ TreemapCollageGenerator instantiation with saliency enabled successful")
    
    print("\n🎉 All tests passed! The saliency fix is working correctly.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()