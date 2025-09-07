# Automated Photobook Generation Service

A FastAPI-based service for creating photobooks with AI-generated covers, image filtering, clustering, and collage creation.

## Features

- **Image Filtering**: Remove blurry and similar images
- **Image Clustering**: Group similar images together
- **Collage Creation**: Generate treemap-style collages
- **AI Cover Generation**: Create front and back covers using AI
- **Configurable Processing**: Enable/disable specific features
- **Description Pages**: Generate styled description pages for each day

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set environment variables:
```bash
# Required for AI cover generation
GEMINI_API_KEY=your_gemini_api_key

# Required for image hosting
IMGBB_API_KEY=your_imgbb_api_key
```

3. Run the service:
```bash
python Photobook_service.py
```

The service will be available at `http://localhost:8080`
The service will be available at `https://travel-planner-agent-662093589669.europe-west1.run.app`

## API Endpoints

### 1. Health Check

**GET** `/`
- **Description**: Basic health check
- **Response**:
```json
{
  "service": "Photobook Service",
  "status": "running",
  "version": "1.0.0",
  "timestamp": "2025-09-07T10:30:00"
}
```

**GET** `/health`
- **Description**: Detailed health check with service status
- **Response**:
```json
{
  "status": "healthy",
  "services": {
    "filter_service": "initialized",
    "clustering_service": "initialized", 
    "collage_generator": "initialized"
  },
  "timestamp": "2025-09-07T10:30:00"
}
```

### 2. Process Photobook

**POST** `/process-photobook`
- **Description**: Main endpoint to process a complete photobook
- **Request Body**:
```json
{
  "days": {
    "day1": {
      "description": "A beautiful day at the beach with family",
      "image_urls": [
        "https://example.com/image1.jpg",
        "https://example.com/image2.jpg",
        "https://example.com/image3.jpg"
      ]
    },
    "day2": {
      "description": "Exploring the mountains and hiking trails",
      "image_urls": [
        "https://example.com/image4.jpg",
        "https://example.com/image5.jpg"
      ]
    }
  }
}
```

- **Response**:
```json
{
  "status": "success",
  "message": "Successfully processed 2 days with covers",
  "results": {
    "Front Cover": "https://i.ibb.co/abc123/photobook-front-cover.jpg",
    "days": [
      {
        "name": "day1",
        "page_urls": [
          "https://i.ibb.co/def456/day1-description.jpg",
          "https://i.ibb.co/ghi789/day1-cluster-0-collage.jpg",
          "https://i.ibb.co/jkl012/day1-cluster-1-collage.jpg"
        ]
      },
      {
        "name": "day2",
        "page_urls": [
          "https://i.ibb.co/mno345/day2-description.jpg",
          "https://i.ibb.co/pqr678/day2-cluster-0-single.jpg",
          "https://i.ibb.co/stu901/blank-page.jpg"
        ]
      }
    ],
    "Back_cover": "https://i.ibb.co/vwx234/photobook-back-cover.jpg"
  }
}
```


### 4. Configuration Management

**GET** `/config`
- **Description**: Get current processing configuration
- **Response**:
```json
{
  "status": "success",
  "message": "Current configuration retrieved",
  "current_config": {
    "enable_blur_detection": true,
    "enable_similarity_removal": true,
    "enable_saliency_crop": true
  }
}
```

**POST** `/config`
- **Description**: Update processing configuration
- **Request Body**:
```json
{
  "enable_blur_detection": false,
  "enable_similarity_removal": true,
  "enable_saliency_crop": false
}
```

- **Response**:
```json
{
  "status": "success",
  "message": "Configuration updated successfully",
  "current_config": {
    "enable_blur_detection": false,
    "enable_similarity_removal": true,
    "enable_saliency_crop": false
  }
}
```

## Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `enable_blur_detection` | `true` | Remove blurry images during filtering |
| `enable_similarity_removal` | `true` | Remove similar/duplicate images |
| `enable_saliency_crop` | `true` | Use saliency-based cropping in collages |

## Example Usage

### Using curl

1. **Process a photobook**:
```bash
curl -X POST "http://localhost:8080/process-photobook" \
  -H "Content-Type: application/json" \
  -d '{
    "days": {
      "vacation_day1": {
        "description": "First day of our amazing vacation",
        "image_urls": [
          "https://example.com/beach1.jpg",
          "https://example.com/beach2.jpg"
        ]
      }
    }
  }'
```

2. **Update configuration**:
```bash
curl -X POST "http://localhost:8080/config" \
  -H "Content-Type: application/json" \
  -d '{
    "enable_blur_detection": false,
    "enable_similarity_removal": true,
    "enable_saliency_crop": true
  }'
```

3. **Check health**:
```bash
curl "http://localhost:8080/health"
```

### Using Python requests

```python
import requests

# Process photobook
data = {
    "days": {
        "day1": {
            "description": "Beautiful sunset at the beach",
            "image_urls": [
                "https://example.com/sunset1.jpg",
                "https://example.com/sunset2.jpg"
            ]
        }
    }
}

response = requests.post("http://localhost:8080/process-photobook", json=data)
result = response.json()
print(result["results"])
```

## Processing Pipeline

1. **Input Validation**: Validate request data and image URLs
2. **AI Cover Generation**: Generate front and back covers using Gemini AI
3. **For each day**:
   - Create description page with styled text
   - Filter images (remove blurry/similar if enabled)
   - Cluster images using visual similarity
   - Create collages for each cluster
   - Upload all images to ImgBB
4. **Post-processing**: Add blank pages if needed for even page count
5. **Response**: Return structured URLs for all generated content

## Error Handling

All endpoints return error responses in this format:
```json
{
  "status": "error",
  "message": "Detailed error description"
}
```

Common HTTP status codes:
- `200`: Success
- `400`: Bad Request (invalid input)
- `500`: Internal Server Error

## Dependencies

- FastAPI
- PIL (Pillow)
- OpenCV
- scikit-learn
- numpy
- requests
- google-generativeai

See `requirements.txt` for complete list.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | Optional | For AI cover generation |
| `IMGBB_API_KEY` | Required | For image hosting |
| `PORT` | Optional | Server port (default: 8080) |
