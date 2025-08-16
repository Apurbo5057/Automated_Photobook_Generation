#!/usr/bin/env python3
"""
Test the Runware.ai API call directly
"""

import requests
import json
from datetime import datetime

def test_runware_api():
    """Test the Runware.ai API call"""
    print("Testing Runware.ai API...")
    
    try:
        runware_api_key = "CU9xi1ZLJKK5SwScOKqZWie6soCKXviL"
        runware_url = "https://api.runware.ai/v1"
        
        # Simple test prompt
        prompt = "A beautiful photobook cover with artistic design, travel theme, professional layout"
        
        # Prepare request data
        request_data = [
            {
                "taskType": "authentication",
                "apiKey": runware_api_key
            },
            {
                "taskType": "imageInference",
                "taskUUID": f"test-cover-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                "positivePrompt": prompt,
                "width": 512,
                "height": 768,
                "model": "civitai:102438@133677",
                "numberResults": 1
            }
        ]
        
        print(f"Request data: {json.dumps(request_data, indent=2)}")
        
        # Make request
        response = requests.post(
            runware_url,
            headers={'Content-Type': 'application/json'},
            data=json.dumps(request_data),
            timeout=120
        )
        
        print(f"Response status: {response.status_code}")
        print(f"Response headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Success! Response: {json.dumps(result, indent=2)}")
            
            # Try to extract image URL
            data_items = result.get("data", [])
            for item in data_items:
                if item.get("taskType") == "imageInference" and "imageURL" in item:
                    print(f"✅ Generated image URL: {item['imageURL']}")
                    return True
                    
        else:
            print(f"❌ Error response: {response.text}")
            
        return False
        
    except Exception as e:
        print(f"❌ Exception occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_runware_api()
