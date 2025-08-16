#!/usr/bin/env python3
"""
Simple test for single image collage functionality
"""

import numpy as np
from PIL import Image
from TreeMap_collage_creation import TreemapCollageGenerator

def test_single_image_collage():
    """Test the single image collage creation"""
    print("Testing single image collage functionality...")
    
    try:
        # Create generator
        generator = TreemapCollageGenerator(
            canvas_width=1200,
            canvas_height=1600,
            spacing=4,
            border_size=2
        )
        
        # Test with a sample image URL
        test_url = "https://i.ibb.co/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg"
        
        print(f"Creating single image collage for: {test_url}")
        
        # Create single image collage
        collage = generator.create_single_image_collage(
            test_url,
            bg_color=(248, 249, 250),
            border_color=(255, 255, 255)
        )
        
        if collage is not None and collage.shape[0] > 0 and collage.shape[1] > 0:
            print(f"✅ Single image collage created successfully!")
            print(f"   Collage dimensions: {collage.shape}")
            
            # Save locally for testing
            pil_image = Image.fromarray(collage.astype(np.uint8))
            pil_image.save("test_single_collage.jpg", quality=95)
            print("   Saved as test_single_collage.jpg")
            
        else:
            print("❌ Failed to create single image collage")
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_single_image_collage()
