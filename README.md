# Photobook Service

A FastAPI-based service for creating photobook pages with intelligent image filtering, clustering, and collage generation.

## Features

- **Image Filtering**: Removes blurry and duplicate/similar images
- **Image Clustering**: Groups semantically similar images using CLIP embeddings
- **Collage Generation**: Creates treemap-style collages with optimal layouts
- **Description Pages**: Generates styled text pages for each day
- **Cloud Upload**: Automatically uploads all generated content to ImgBB
- **RESTful API**: Easy integration with web and mobile applications

## API Overview

### Main Endpoint: `/process-photobook`

Processes a complete photobook with multiple days.

**Request Format:**
```json
{
  "days": {
    "day1": {
      "description": "We went to the sea and enjoyed the beautiful sunset...",
      "image_urls": [
        "https://example.com/image1.jpg",
        "https://example.com/image2.jpg"
      ]
    },
    "day2": {
      "description": "Mountain hiking adventure...",
      "image_urls": [
        "https://example.com/image3.jpg",
        "https://example.com/image4.jpg"
      ]
    }
  }
}
```

**Response Format:**
```json
{
  "status": "success",
  "message": "Successfully processed 2 days",
  "results": {
    "day1": [
      "https://i.ibb.co/xxx/day1_description.jpg",
      "https://i.ibb.co/xxx/day1_cluster_0_collage.jpg",
      "https://i.ibb.co/xxx/day1_cluster_1_collage.jpg"
    ],
    "day2": [
      "https://i.ibb.co/xxx/day2_description.jpg",
      "https://i.ibb.co/xxx/day2_cluster_0_collage.jpg"
    ]
  },
  "processing_stats": {
    "day1": {
      "filtering": {"kept": 8, "removed_blur": 2, "removed_similarity": 1},
      "clustering": {"num_clusters": 2},
      "collages_created": 2
    }
  }
}
```

## File Structure

```
photobook-service/
├── photobook_service.py      # Main FastAPI service
├── Image_filter.py           # Image filtering service
├── Image_clustering.py       # Image clustering service  
├── TreeMap_collage_creation.py # Collage generation service
├── requirements.txt          # Python dependencies
├── Dockerfile               # Container configuration
├── render.yaml              # Render deployment config
├── test_service.py          # Test script
└── README.md               # This file
```

## Local Development Setup

### Prerequisites
- Python 3.9+
- pip

### Installation

1. **Clone/Download the project files**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the service:**
```bash
python photobook_service.py
```

The service will be available at `http://localhost:8000`

### Testing