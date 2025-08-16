#!/usr/bin/env python3
"""
Test script for the new AI cover generation and single image collage functionality
"""

import asyncio
import json
from Photobook_service import PhotobookService, DayData

async def test_single_image_collage():
    """Test single image collage creation"""
    print("=== Testing Single Image Collage ===")
    
    try:
        service = PhotobookService()
        
        # Test single image collage
        single_image_url = "https://i.ibb.co/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg"
        
        single_collage = service.collage_generator.create_single_image_collage(
            single_image_url,
            bg_color=(248, 249, 250),
            border_color=(255, 255, 255)
        )
        
        # Upload to test
        upload_url = service.upload_to_imgbb(single_collage, "test_single_collage")
        if upload_url:
            print(f"✅ Single image collage created and uploaded: {upload_url}")
        else:
            print("❌ Failed to upload single image collage")
            
    except Exception as e:
        print(f"❌ Error testing single image collage: {str(e)}")

async def test_ai_cover_generation():
    """Test AI cover generation"""
    print("\n=== Testing AI Cover Generation ===")
    
    try:
        service = PhotobookService()
        
        # Test descriptions
        test_descriptions = [
            "Beautiful day exploring the mountains with hiking and scenic views",
            "Visited the local markets and tried amazing street food",
            "Relaxing day at the beach with crystal clear waters"
        ]
        
        # Generate front cover prompt
        front_prompt = service.generate_cover_prompt(test_descriptions, "front")
        print(f"Front cover prompt: {front_prompt}")
        
        # Generate back cover prompt  
        back_prompt = service.generate_cover_prompt(test_descriptions, "back")
        print(f"Back cover prompt: {back_prompt}")
        
        # Test AI cover generation (this might fail if Runware API key is invalid)
        # front_cover_url = service.generate_ai_cover(front_prompt, "front")
        # if front_cover_url:
        #     print(f"✅ Front cover generated: {front_cover_url}")
        # else:
        #     print("❌ Failed to generate front cover")
            
        print("✅ Cover prompt generation test completed")
        
    except Exception as e:
        print(f"❌ Error testing AI cover generation: {str(e)}")

async def test_full_photobook_with_covers():
    """Test full photobook processing with covers"""
    print("\n=== Testing Full Photobook with Covers ===")
    
    try:
        service = PhotobookService()
        
        # Sample request data
        from Photobook_service import PhotobookRequest, DayData
        
        request_data = PhotobookRequest(
            days={
                "Day 1": DayData(
                    description="Amazing mountain hiking adventure with breathtaking views",
                    image_urls=[
                        "https://i.ibb.co/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg"
                    ]
                ),
                "Day 2": DayData(
                    description="Exploring the city and local cuisine", 
                    image_urls=[
                        "https://i.ibb.co/xSfnm3pD/edgar-n-KC772-R-qog-unsplash.jpg",
                        "https://i.ibb.co/Mkts0K1s/fernando-alvarez-rodriguez-M7-Gdd-Pq-Jowg-unsplash.jpg"
                    ]
                )
            }
        )
        
        # Process photobook
        result = await service.process_photobook(request_data)
        
        print(f"Status: {result.status}")
        print(f"Message: {result.message}")
        
        if result.results:
            print("Generated content:")
            for day_name, urls in result.results.items():
                print(f"  {day_name}: {len(urls)} items")
                for url in urls:
                    print(f"    - {url}")
        
        if result.processing_stats:
            print(f"Processing stats: {json.dumps(result.processing_stats, indent=2)}")
        
        print("✅ Full photobook test completed")
        
    except Exception as e:
        print(f"❌ Error testing full photobook: {str(e)}")

async def main():
    """Run all tests"""
    print("Starting photobook service tests...\n")
    
    await test_single_image_collage()
    await test_ai_cover_generation()
    await test_full_photobook_with_covers()
    
    print("\n🎉 All tests completed!")

if __name__ == "__main__":
    asyncio.run(main())
