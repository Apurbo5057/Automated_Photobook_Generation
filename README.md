# Photobook Service

A powerful FastAPI-based service for creating intelligent photobook pages with advanced image processing, clustering, and collage generation capabilities.

## ✨ Features

- **🔍 Smart Image Filtering**: Automatically removes blurry and duplicate/similar images using:
  - Blur detection with Laplacian variance analysis
  - Similarity detection using perceptual hashing and feature clustering
- **🎯 Intelligent Image Clustering**: Groups semantically similar images using Sentence Transformers with CLIP embeddings for efficient, memory-optimized clustering
- **🎨 Advanced Collage Generation**: Creates beautiful treemap-style collages with:
  - Optimal layouts and full canvas coverage
  - Saliency-based cropping for better composition
  - Customizable strategies (hierarchy, balanced, equal)
- **📄 Styled Description Pages**: Generates beautifully formatted text pages for each day with fallback font support
- **☁️ Cloud Upload**: Automatic upload of all generated content to ImgBB
- **🚀 RESTful API**: Easy integration with web and mobile applications
- **📊 Detailed Analytics**: Comprehensive processing statistics and health checks
- **🐳 Deployment Ready**: Dockerized for local development and configured for Render.com deployment

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip
- Docker (optional)
- ImgBB API key ([Get one here](https://imgbb.com/))

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd photobook-service
   ```

2. **Set up environment variables**
   ```bash
   # Create a .env file
   echo "IMGBB_API_KEY=your_api_key_here" > .env
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the service**
   ```bash
   uvicorn Photobook_service:app --host 0.0.0.0 --port 8000 --reload
   ```

5. **Access the service**
   - API: http://localhost:8000
   - Health check: http://localhost:8000/health
   - API docs: http://localhost:8000/docs

## 📡 API Reference

### Main Endpoint

#### `POST /process-photobook`
Process a complete photobook with multiple days.

**Request Body:**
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

**Response:**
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
      "filtering": {
        "kept": 8,
        "removed_blur": 2,
        "removed_similarity": 1
      },
      "clustering": {
        "num_clusters": 2
      },
      "collages_created": 2
    }
  }
}
```

### Additional Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Basic health check and service info |
| `GET` | `/health` | Detailed health check with service status |
| `POST` | `/process-day` | Process a single day (testing endpoint) |

### Example Usage

```bash
curl -X POST "http://localhost:8000/process-day?day_name=test_day" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "A wonderful photography session capturing the beauty of nature. We explored various landscapes and documented our journey through these stunning images.",
    "image_urls": [
      "https://i.ibb.co/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg",
      "https://i.ibb.co/xSfnm3pD/edgar-n-KC772-R-qog-unsplash.jpg",
      "https://i.ibb.co/Mkts0K1s/fernando-alvarez-rodriguez-M7-Gdd-Pq-Jowg-unsplash.jpg",
      "https://i.ibb.co/wFzHfbg9/francesca-saraco-d-S27-XGg-Ry-Q-unsplash.jpg"
    ]
  }'
```
### Response 
```json
{
    "status": "success",
    "day_name": "test_day",
    "result": {
        "day_name": "test_day",
        "original_image_count": 8,
        "description_page": "https://i.ibb.co/5g7bPSHJ/test-day-description.jpg",
        "collage_images": ["https://i.ibb.co/MDPw1gWR/test-day-cluster-0-collage.jpg", "https://i.ibb.co/zHsw0gcx/test-day-cluster-1-collage.jpg", "https://i.ibb.co/vCx0ZBt7/test-day-cluster-2-collage.jpg"],
        "processing_stats": {
            "filtering": {
                "kept": 8,
                "removed_blur": 0,
                "removed_similarity": 0,
                "total_removed": 0
            },
            "clustering": {
                "num_clusters": 3,
                "cluster_sizes": {
                    "cluster_0": 4,
                    "cluster_1": 2,
                    "cluster_2": 2
                }
            },
            "collages_created": 3
        }
    }
}
```


## 🏗️ Project Structure

```
photobook-service/
├── 📄 Photobook_service.py           # Main FastAPI application
├── 🔍 Image_filter.py                # Image filtering and quality control
├── 🎯 new_image_clustering.py        # Advanced image clustering with CLIP
├── 🎨 TreeMap_collage_creation.py    # Intelligent collage generation
├── 📋 requirements.txt               # Python dependencies
├── 🐳 Dockerfile                     # Container configuration
├── ⚙️ render.yaml                    # Render.com deployment config
├── 📖 README.md                      # This documentation
└── 🔐 .env                           # Environment variables (create this)
```

## 🐳 Docker Setup

### Build and Run Locally

```bash
# Build the image
docker build -t photobook-service .

# Run with environment file
docker run -p 8000:8000 --env-file .env photobook-service

# Or run with inline environment variable
docker run -p 8000:8000 -e IMGBB_API_KEY=your_key_here photobook-service
```

## 🌐 Deployment on Render.com

1. **Create a Web Service** on [Render.com](https://render.com)
2. **Connect your GitHub repository**
3. **Configure environment variables** in the Render dashboard:
   - Go to Environment → Add Secret
   - Set `IMGBB_API_KEY` with your API key
4. **Deploy** - Render will automatically use the `render.yaml` configuration

The service uses `/health` endpoint for health checks during deployment.

## 🧪 Testing

### Individual Module Testing

Each module includes built-in test functions:

```bash
# Test image filtering
python Image_filter.py

# Test clustering
python new_image_clustering.py

# Test collage generation
python TreeMap_collage_creation.py
```

### API Testing

Use tools like Postman, curl, or the built-in FastAPI docs at `/docs` to test the API endpoints.

## 🔧 Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `IMGBB_API_KEY` | Yes | API key for ImgBB image hosting service |

### Custom Fonts

The service supports custom fonts for description pages. Place font files in the project directory:
- `EagleHorizonP.ttf`
- `RusticRoadway.otf`

If custom fonts are not found, the service will fallback to system default fonts.

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| **Clustering fails** | Ensure `sentence-transformers` is properly installed |
| **Upload errors** | Verify `IMGBB_API_KEY` is set and valid (check rate limits on free tier) |
| **Font rendering issues** | Add custom font files to project directory |
| **Memory errors** | Increase server resources or upgrade hosting plan |
| **CUDA/PyTorch issues** | Service runs on CPU by default for better compatibility |

### Debug Mode

Run with debug logging:
```bash
uvicorn Photobook_service:app --host 0.0.0.0 --port 8000 --reload --log-level debug
```

## 🤝 Contributing

We welcome contributions! Here's how to get started:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Make your changes**
4. **Add tests** if applicable
5. **Commit your changes**
   ```bash
   git commit -m 'Add some amazing feature'
   ```
6. **Push to the branch**
   ```bash
   git push origin feature/amazing-feature
   ```
7. **Open a Pull Request**

### Development Guidelines

- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Include tests for new features
- Update documentation as needed

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [FastAPI](https://fastapi.tiangolo.com/)
- Image processing powered by [OpenCV](https://opencv.org/)
- Semantic clustering using [Sentence Transformers](https://www.sbert.net/)
- Image hosting via [ImgBB](https://imgbb.com/)

## 📞 Support

If you encounter any issues or have questions:

1. **Check the troubleshooting section** above
2. **Search existing issues** on GitHub
3. **Create a new issue** with:
   - Detailed description of the problem
   - Steps to reproduce
   - Error logs (if applicable)
   - Environment details

---

**Made with ❤️ for creating beautiful photobook memories**