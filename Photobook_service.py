from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import asyncio
import base64
import io
import requests
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from datetime import datetime
import traceback
import logging
from dotenv import load_dotenv
import os

load_dotenv()

# Import your existing classes
from Image_filter import ImageFilterService
from new_image_clustering import ImageClusteringService
from TreeMap_collage_creation import TreemapCollageGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Photobook Service",
    description="A service for creating photobook pages with filtered, clustered, and collage images",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("FastAPI startup event triggered")
    try:
        # Don't initialize service here, just log that we're ready
        logger.info("Application startup completed - services will be initialized on first use")
    except Exception as e:
        logger.error(f"Startup error: {str(e)}")
        # Don't raise the error to allow the service to start anyway

# Pydantic models for request/response
class DayData(BaseModel):
    description: str = Field(..., description="Description text for the day")
    image_urls: List[str] = Field(..., description="List of image URLs for the day")

class PhotobookRequest(BaseModel):
    days: Dict[str, DayData] = Field(..., description="Dictionary of day data")

class PhotobookResponse(BaseModel):
    status: str
    message: str
    results: Optional[Dict[str, List[str]]] = None
    processing_stats: Optional[Dict] = None

class PhotobookService:
    """Main service class for processing photobook requests"""
    
    def __init__(self):
        logger.info("Initializing PhotobookService...")
        
        try:
            self.imgbb_api_key = os.getenv("IMGBB_API_KEY") or "ab0d5d0d0a2c3ae40977a208fb983801"
            self.imgbb_upload_url = "https://api.imgbb.com/1/upload"
            logger.info("API configuration loaded")
            
            # Initialize services with error handling
            logger.info("Initializing ImageFilterService...")
            self.filter_service = ImageFilterService(
                blur_threshold=100.0,
                similarity_threshold=0.90,
                request_timeout=60
            )
            logger.info("ImageFilterService initialized successfully")
            
            logger.info("Initializing ImageClusteringService...")
            self.clustering_service = ImageClusteringService(
                request_timeout=60
            )
            logger.info("ImageClusteringService initialized successfully")
            
            logger.info("Initializing TreemapCollageGenerator...")
            self.collage_generator = TreemapCollageGenerator(
                canvas_width=1200,
                canvas_height=1600,
                spacing=4,
                border_size=2
            )
            logger.info("TreemapCollageGenerator initialized successfully")
            
            logger.info("PhotobookService initialization completed successfully")
            
        except Exception as e:
            logger.error(f"Error during PhotobookService initialization: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def create_description_page(self, description: str, day_name: str, 
                              canvas_width: int = 1200, canvas_height: int = 1600) -> np.ndarray:
        """
        Create a description page with text and styling.
        
        Args:
            description: Text description
            day_name: Name of the day
            canvas_width: Width of the canvas
            canvas_height: Height of the canvas
            
        Returns:
            Description page as numpy array
        """
        # Create a white canvas
        img = Image.new('RGB', (canvas_width, canvas_height), color='white')
        draw = ImageDraw.Draw(img)
        
        # Try to use a nice font, fallback to default if not available
        title_font = None
        text_font = None
        
        # Try to load custom fonts with multiple fallback options
        font_paths = [
            "EagleHorizonP.ttf",
            "/app/EagleHorizonP.ttf",
            "./EagleHorizonP.ttf"
        ]
        
        for font_path in font_paths:
            try:
                if os.path.exists(font_path):
                    title_font = ImageFont.truetype(font_path, 48)
                    break
            except Exception as e:
                logger.warning(f"Could not load title font from {font_path}: {e}")
                continue
        
        font_paths = [
            "RusticRoadway.otf", 
            "/app/RusticRoadway.otf",
            "./RusticRoadway.otf"
        ]
        
        for font_path in font_paths:
            try:
                if os.path.exists(font_path):
                    text_font = ImageFont.truetype(font_path, 24)
                    break
            except Exception as e:
                logger.warning(f"Could not load text font from {font_path}: {e}")
                continue
        
        # Use default font if custom fonts couldn't be loaded
        if title_font is None:
            try:
                title_font = ImageFont.load_default()
                logger.info("Using default font for title")
            except:
                title_font = ImageFont.load_default()
                
        if text_font is None:
            try:
                text_font = ImageFont.load_default()
                logger.info("Using default font for text")
            except:
                text_font = ImageFont.load_default()
        
        # Colors
        title_color = (51, 51, 51)  # Dark gray
        text_color = (85, 85, 85)   # Medium gray
        accent_color = (178, 190, 181)  # Sage green
        
        # Draw title
        title = day_name.title()
        title_bbox = draw.textbbox((0, 0), title, font=title_font)
        title_width = title_bbox[2] - title_bbox[0]
        title_x = (canvas_width - title_width) // 2
        title_y = 100
        
        draw.text((title_x, title_y), title, fill=title_color, font=title_font)
        
        # Draw decorative line under title
        line_y = title_y + title_bbox[3] - title_bbox[1] + 20
        line_margin = 200
        draw.rectangle([line_margin, line_y, canvas_width - line_margin, line_y + 3], 
                      fill=accent_color)
        
        # Wrap and draw description text
        words = description.split()
        lines = []
        current_line = []
        max_width = canvas_width - 120  # Margins
        
        for word in words:
            test_line = ' '.join(current_line + [word])
            test_bbox = draw.textbbox((0, 0), test_line, font=text_font)
            test_width = test_bbox[2] - test_bbox[0]
            
            if test_width <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                    current_line = [word]
                else:
                    lines.append(word)  # Single word is too long
        
        if current_line:
            lines.append(' '.join(current_line))
        
        # Draw description text
        text_y = line_y + 80
        line_height = 35
        
        for line in lines:
            if text_y + line_height > canvas_height - 100:  # Stop if too close to bottom
                break
            draw.text((60, text_y), line, fill=text_color, font=text_font)
            text_y += line_height
        
        # Add date at the bottom
        date_str = datetime.now().strftime("%B %d, %Y")
        date_bbox = draw.textbbox((0, 0), date_str, font=text_font)
        date_width = date_bbox[2] - date_bbox[0]
        date_x = (canvas_width - date_width) // 2
        date_y = canvas_height - 80
        
        draw.text((date_x, date_y), date_str, fill=accent_color, font=text_font)
        
        return np.array(img)
    
    def upload_to_imgbb(self, image_array: np.ndarray, filename: str = None) -> Optional[str]:
        """
        Upload image to ImgBB and return the URL.
        
        Args:
            image_array: Image as numpy array
            filename: Optional filename
            
        Returns:
            URL of uploaded image or None if failed
        """
        try:
            # Convert numpy array to PIL Image
            pil_image = Image.fromarray(image_array.astype(np.uint8))
            
            # Convert to bytes
            buffer = io.BytesIO()
            pil_image.save(buffer, format='JPEG', quality=85, optimize=True)
            image_bytes = buffer.getvalue()
            
            # Encode to base64
            image_b64 = base64.b64encode(image_bytes).decode('utf-8')
            
            # Prepare upload data
            data = {
                'key': self.imgbb_api_key,
                'image': image_b64,
                'expiration': 0  # No expiration
            }
            
            if filename:
                data['name'] = filename
            
            # Upload to ImgBB
            response = requests.post(self.imgbb_upload_url, data=data, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            if result.get('success'):
                return result['data']['url']
            else:
                logger.error(f"ImgBB upload failed: {result}")
                return None
                
        except Exception as e:
            logger.error(f"Error uploading to ImgBB: {str(e)}")
            return None
    
    async def process_day(self, day_name: str, day_data: DayData) -> Dict:
        """
        Process a single day's data.
        
        Args:
            day_name: Name of the day
            day_data: Day data containing description and image URLs
            
        Returns:
            Dictionary with processing results
        """
        logger.info(f"Processing {day_name} with {len(day_data.image_urls)} images")
        
        results = {
            'day_name': day_name,
            'original_image_count': len(day_data.image_urls),
            'description_page': None,
            'collage_images': [],
            'processing_stats': {}
        }
        
        try:
            # Step 1: Create description page
            logger.info(f"Creating description page for {day_name}")
            description_page = self.create_description_page(day_data.description, day_name)
            
            # Upload description page
            desc_filename = f"{day_name}_description"
            desc_url = self.upload_to_imgbb(description_page, desc_filename)
            if desc_url:
                results['description_page'] = desc_url
                logger.info(f"Description page uploaded: {desc_url}")
            else:
                logger.warning(f"Failed to upload description page for {day_name}")
            
            # Step 2: Filter images (remove blurry and similar images)
            if not day_data.image_urls:
                logger.info(f"No images to process for {day_name}")
                return results
            
            logger.info(f"Filtering images for {day_name}")
            filter_results = self.filter_service.filter_images(
                day_data.image_urls, 
                keep_best_quality=True
            )
            
            filtered_urls = filter_results['filtered_urls']
            results['processing_stats']['filtering'] = filter_results['statistics']
            
            logger.info(f"Filtered {len(day_data.image_urls)} -> {len(filtered_urls)} images")
            
            if not filtered_urls:
                logger.info(f"No images remaining after filtering for {day_name}")
                return results
            
            # Step 3: Cluster images
            logger.info(f"Clustering images for {day_name}")
            clusters = self.clustering_service.cluster_images(
                filtered_urls,
                max_clusters=6,
                min_cluster_size=1,  # Allow single image clusters
                prefer_method="silhouette"
            )
            
            results['processing_stats']['clustering'] = {
                'num_clusters': len(clusters),
                'cluster_sizes': {k: len(v) for k, v in clusters.items()}
            }
            
            logger.info(f"Created {len(clusters)} clusters for {day_name}")
            
            # Step 4: Create collages for each cluster
            collage_urls = []
            
            for cluster_idx, (cluster_name, cluster_urls) in enumerate(clusters.items()):
                logger.info(f"Processing cluster {cluster_name} with {len(cluster_urls)} images")
                
                try:
                    if len(cluster_urls) == 1:
                        # Single image - upload directly
                        single_img = self.collage_generator.download_image(cluster_urls[0])
                        if single_img is not None:
                            filename = f"{day_name}_cluster_{cluster_idx}_single"
                            single_url = self.upload_to_imgbb(single_img, filename)
                            if single_url:
                                collage_urls.append(single_url)
                                logger.info(f"Single image uploaded: {single_url}")
                    else:
                        # Multiple images - create collage
                        collage = self.collage_generator.create_collage(
                            image_urls=cluster_urls,
                            size_strategy="balanced",
                            bg_color=(248, 249, 250),
                            border_color=(255, 255, 255),
                            crop_focus="saliency",
                            saliency_blend=0.6
                        )
                        
                        # Upload collage
                        filename = f"{day_name}_cluster_{cluster_idx}_collage"
                        collage_url = self.upload_to_imgbb(collage, filename)
                        if collage_url:
                            collage_urls.append(collage_url)
                            logger.info(f"Collage uploaded: {collage_url}")
                        
                except Exception as e:
                    logger.error(f"Error processing cluster {cluster_name}: {str(e)}")
                    continue
            
            results['collage_images'] = collage_urls
            results['processing_stats']['collages_created'] = len(collage_urls)
            
            logger.info(f"Completed processing {day_name}: {len(collage_urls)} collages created")
            
        except Exception as e:
            logger.error(f"Error processing {day_name}: {str(e)}")
            logger.error(traceback.format_exc())
            results['error'] = str(e)
        
        return results
    
    async def process_photobook(self, request_data: PhotobookRequest) -> PhotobookResponse:
        """
        Process entire photobook request.
        
        Args:
            request_data: Photobook request data
            
        Returns:
            PhotobookResponse with results
        """
        logger.info(f"Processing photobook with {len(request_data.days)} days")
        
        try:
            # Process each day
            day_results = {}
            processing_stats = {}
            
            for day_name, day_data in request_data.days.items():
                day_result = await self.process_day(day_name, day_data)
                
                # Format result for response
                day_output = []
                if day_result.get('description_page'):
                    day_output.append(day_result['description_page'])
                
                day_output.extend(day_result.get('collage_images', []))
                day_results[day_name] = day_output
                
                # Collect stats
                processing_stats[day_name] = day_result.get('processing_stats', {})
            
            return PhotobookResponse(
                status="success",
                message=f"Successfully processed {len(request_data.days)} days",
                results=day_results,
                processing_stats=processing_stats
            )
            
        except Exception as e:
            logger.error(f"Error processing photobook: {str(e)}")
            logger.error(traceback.format_exc())
            
            return PhotobookResponse(
                status="error",
                message=f"Failed to process photobook: {str(e)}"
            )

# Global service instance - will be initialized on first use
photobook_service = None

def get_photobook_service():
    """Get or create the photobook service instance"""
    global photobook_service
    if photobook_service is None:
        logger.info("Creating PhotobookService instance...")
        photobook_service = PhotobookService()
    return photobook_service

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "Photobook Service",
        "status": "running",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health():
    """Detailed health check"""
    try:
        # Simple health check without initializing heavy services
        return {
            "status": "healthy",
            "services": {
                "fastapi": "running",
                "timestamp": datetime.now().isoformat()
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@app.get("/health/deep")
async def health_deep():
    """Deep health check that initializes services"""
    try:
        # Try to get the service instance to check if it can be initialized
        service = get_photobook_service()
        return {
            "status": "healthy",
            "services": {
                "filter_service": "initialized",
                "clustering_service": "initialized", 
                "collage_generator": "initialized"
            },
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Deep health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@app.post("/process-photobook", response_model=PhotobookResponse)
async def process_photobook(request: PhotobookRequest):
    """
    Process a photobook request.
    
    This endpoint:
    1. Creates description pages for each day
    2. Filters images (removes blurry and similar images)
    3. Clusters remaining images
    4. Creates collages for each cluster
    5. Uploads all images to ImgBB
    6. Returns URLs for all generated content
    """
    logger.info("Received photobook processing request")
    
    if not request.days:
        raise HTTPException(status_code=400, detail="No days provided in request")
    
    # Validate image URLs
    for day_name, day_data in request.days.items():
        if not day_data.image_urls:
            logger.warning(f"No image URLs provided for {day_name}")
    
    try:
        service = get_photobook_service()
        result = await service.process_photobook(request)
        return result
        
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/process-day")
async def process_single_day(day_name: str, day_data: DayData):
    """
    Process a single day (useful for testing).
    """
    logger.info(f"Processing single day: {day_name}")
    
    try:
        service = get_photobook_service()
        result = await service.process_day(day_name, day_data)
        return {
            "status": "success",
            "day_name": day_name,
            "result": result
        }
        
    except Exception as e:
        logger.error(f"Error processing day {day_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing day: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get('PORT', 8080)), log_level="info")