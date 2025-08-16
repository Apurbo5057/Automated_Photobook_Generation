#!/usr/bin/env python3
"""
Quick test of the photobook service with improved error handling
"""

import asyncio
import json
import sys
from Photobook_service import PhotobookService, PhotobookRequest, DayData

async def test_photobook_service():
    """Test the photobook service"""
    print("=== Testing Photobook Service ===")
    
    try:
        # Sample request data
        request_data = PhotobookRequest(
            days={
                "Day 1": DayData(
                    description="Amazing mountain hiking adventure with breathtaking views and crystal clear lakes",
                    image_urls=[
                        "https://i.ibb.co/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg"
                    ]
                ),
                "Day 2": DayData(
                    description="Exploring the charming city streets and tasting delicious local cuisine", 
                    image_urls=[
                        "https://i.ibb.co/xSfnm3pD/edgar-n-KC772-R-qog-unsplash.jpg",
                        "https://i.ibb.co/Mkts0K1s/fernando-alvarez-rodriguez-M7-Gdd-Pq-Jowg-unsplash.jpg"
                    ]
                )
            }
        )
        
        print("Creating PhotobookService...")
        service = PhotobookService()
        
        print("Processing photobook...")
        result = await service.process_photobook(request_data)
        
        print(f"\nStatus: {result.status}")
        print(f"Message: {result.message}")
        
        if result.results:
            print("\nGenerated content:")
            for day_name, urls in result.results.items():
                print(f"  {day_name}: {len(urls)} items")
                for i, url in enumerate(urls, 1):
                    print(f"    {i}. {url}")
        
        if result.processing_stats and result.processing_stats.get("covers"):
            cover_stats = result.processing_stats["covers"]
            print(f"\nCover generation:")
            print(f"  Front cover: {'✅' if cover_stats['front_cover_generated'] else '❌'}")
            print(f"  Back cover: {'✅' if cover_stats['back_cover_generated'] else '❌'}")
            if cover_stats.get('front_cover_url'):
                print(f"  Front cover URL: {cover_stats['front_cover_url']}")
            if cover_stats.get('back_cover_url'):
                print(f"  Back cover URL: {cover_stats['back_cover_url']}")
        
        print("✅ Test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(test_photobook_service())
    sys.exit(0 if success else 1)
