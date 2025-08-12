import requests
import json
from typing import Dict, List

def test_photobook_service(base_url: str = "http://localhost:8000"):
    """
    Test the photobook service with sample data.
    
    Args:
        base_url: Base URL of the service
    """
    
    # Sample test data
    test_data = {
        "days": {
            "day1": {
                "description": "Today we went to the beautiful seaside and enjoyed the sunset. The waves were crashing against the rocks and the sky was painted in brilliant shades of orange and pink. We took many photos of the lighthouse and the seagulls flying overhead.",
                "image_urls": [
                    "https://picsum.photos/800/600?random=1",
                    "https://picsum.photos/800/600?random=2",
                    "https://picsum.photos/800/600?random=3",
                    "https://picsum.photos/800/600?random=4",
                    "https://picsum.photos/800/600?random=5"
                ]
            },
            "day2": {
                "description": "We explored the mountain trails and discovered hidden waterfalls. The hiking was challenging but rewarding, with breathtaking views at every turn. We spotted some wildlife and collected interesting rocks along the way.",
                "image_urls": [
                    "https://picsum.photos/800/600?random=6",
                    "https://picsum.photos/800/600?random=7",
                    "https://picsum.photos/800/600?random=8",
                    "https://picsum.photos/800/600?random=9"
                ]
            }
        }
    }
    
    print("Testing Photobook Service")
    print("=" * 50)
    
    # Test health endpoint
    try:
        print("1. Testing health endpoint...")
        health_response = requests.get(f"{base_url}/health", timeout=10)
        health_response.raise_for_status()
        print(f"✅ Health check passed: {health_response.json()}")
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return
    
    # Test photobook processing
    try:
        print("\n2. Testing photobook processing...")
        print(f"Sending request with {len(test_data['days'])} days...")
        
        response = requests.post(
            f"{base_url}/process-photobook",
            json=test_data,
            timeout=300  # 5 minutes timeout for processing
        )
        response.raise_for_status()
        
        result = response.json()
        print(f"✅ Photobook processing completed!")
        print(f"Status: {result['status']}")
        print(f"Message: {result['message']}")
        
        if result.get('results'):
            print("\nResults:")
            for day, urls in result['results'].items():
                print(f"  {day}: {len(urls)} images generated")
                for i, url in enumerate(urls):
                    print(f"    {i+1}. {url}")
        
        if result.get('processing_stats'):
            print("\nProcessing Statistics:")
            for day, stats in result['processing_stats'].items():
                print(f"  {day}:")
                if 'filtering' in stats:
                    filter_stats = stats['filtering']
                    print(f"    - Filtering: kept {filter_stats['kept']}, removed {filter_stats['total_removed']}")
                if 'clustering' in stats:
                    cluster_stats = stats['clustering']
                    print(f"    - Clustering: {cluster_stats['num_clusters']} clusters")
                if 'collages_created' in stats:
                    print(f"    - Collages: {stats['collages_created']} created")
        
    except requests.exceptions.Timeout:
        print("❌ Request timed out - processing might take longer than expected")
    except Exception as e:
        print(f"❌ Photobook processing failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                print(f"Error details: {error_detail}")
            except:
                print(f"Response content: {e.response.text}")

def test_single_day(base_url: str = "http://localhost:8000"):
    """Test processing a single day"""
    
    single_day_data = {
        "description": "A wonderful day at the park with family and friends. We had a picnic and played games.",
        "image_urls": [
            "https://picsum.photos/800/600?random=10",
            "https://picsum.photos/800/600?random=11",
            "https://picsum.photos/800/600?random=12"
        ]
    }
    
    try:
        print("\n3. Testing single day processing...")
        response = requests.post(
            f"{base_url}/process-day",
            params={"day_name": "test_day"},
            json=single_day_data,
            timeout=180
        )
        response.raise_for_status()
        
        result = response.json()
        print(f"✅ Single day processing completed!")
        print(f"Status: {result['status']}")
        print(f"Day: {result['day_name']}")
        
    except Exception as e:
        print(f"❌ Single day processing failed: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test the Photobook Service")
    parser.add_argument("--url", default="http://localhost:8000", 
                       help="Base URL of the service (default: http://localhost:8000)")
    parser.add_argument("--single-day", action="store_true", 
                       help="Test single day processing only")
    
    args = parser.parse_args()
    
    if args.single_day:
        test_single_day(args.url)
    else:
        test_photobook_service(args.url)
        test_single_day(args.url)