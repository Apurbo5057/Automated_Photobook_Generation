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
import json
import google.generativeai as genai
import uuid
import urllib.parse
from collections import OrderedDict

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
    results: Optional[Dict] = None
    processing_stats: Optional[Dict] = None

class PhotobookConfig(BaseModel):
    enable_blur_detection: bool = Field(False, description="Enable blur detection and removal")
    enable_similarity_removal: bool = Field(False, description="Enable similar image removal")
    enable_saliency_crop: bool = Field(False, description="Enable saliency-based cropping")

class ConfigResponse(BaseModel):
    status: str
    message: str
    current_config: PhotobookConfig

class PhotobookService:
    """Main service class for processing photobook requests"""
    
    def __init__(self):
        logger.info("Initializing PhotobookService...")
        
        try:
            # Initialize image cache to avoid downloading same images multiple times
            self.image_cache = {}  # URL -> PIL Image cache
            
            self.imgbb_api_key = os.getenv("IMGBB_API_KEY") or "ab0d5d0d0a2c3ae40977a208fb983801"
            self.imgbb_upload_url = "https://api.imgbb.com/1/upload"
            
            # Initialize Gemini AI
            self.gemini_api_key = os.getenv("GEMINI_API_KEY")
            self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
            if self.gemini_api_key:
                genai.configure(api_key=self.gemini_api_key)
                self.gemini_client = genai.GenerativeModel(self.gemini_model)
                logger.info("Gemini AI initialized successfully")
            else:
                logger.warning("GEMINI_API_KEY not found - AI cover generation will be disabled")
                self.gemini_client = None
            
            # Pollinations.ai configuration
            self.pollinations_url = "https://image.pollinations.ai/prompt"
            
            # Default fallback cover URLs
            self.default_front_cover_url = "https://i.ibb.co/1GMNW18z/Photobook-Front-Cover-Page-full-page-artwork-with-no-borders-or-background-gaps-Theme-Extract-the-ma.jpg"
            self.default_back_cover_url = "https://i.ibb.co/24c5fpN/photobook-back-cover.jpg"
            
            # Default configuration
            self.config = PhotobookConfig()
            
            logger.info("API configuration loaded")
            
            # Initialize services with error handling
            logger.info("Initializing ImageFilterService...")
            self.filter_service = ImageFilterService(
                blur_threshold=100.0,
                similarity_threshold=0.90,
                request_timeout=120
            )
            logger.info("ImageFilterService initialized successfully")
            
            logger.info("Initializing ImageClusteringService...")
            self.clustering_service = ImageClusteringService(
                request_timeout=120
            )
            logger.info("ImageClusteringService initialized successfully")
            
            logger.info("Initializing TreemapCollageGenerator...")
            self.collage_generator = TreemapCollageGenerator(
                canvas_width=1200,
                canvas_height=1600,
                spacing=4,
                border_size=2,
                enable_saliency_crop=self.config.enable_saliency_crop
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
        # Create canvas with higher resolution for sharper image
        high_res_width = canvas_width * 2
        high_res_height = canvas_height * 2
        
        # Create a visible gradient background with deeper creamy tones
        img = Image.new('RGB', (high_res_width, high_res_height), color='white')
        
        # Create a more pronounced gradient using numpy for efficiency
        gradient_array = np.zeros((high_res_height, high_res_width, 3), dtype=np.uint8)
        
        for y in range(high_res_height):
            # More pronounced gradient from light cream to deeper vintage cream
            ratio = y / high_res_height
            # Start with light vintage cream and go to deeper vintage beige
            r = int(252 - (35 * ratio))   # 252 to 217 (more noticeable change)
            g = int(248 - (30 * ratio))   # 248 to 218 (warm beige gradient)
            b = int(235 - (40 * ratio))   # 235 to 195 (more depth and warmth)
            
            gradient_array[y, :] = [r, g, b]
        
        # Convert numpy array back to PIL Image
        img = Image.fromarray(gradient_array, 'RGB')
        
        draw = ImageDraw.Draw(img)
        
        # Try to use a nice font, fallback to default if not available
        title_font = None
        text_font = None
        
        # Try to load custom fonts with multiple fallback options
        font_paths = [
            # "./kugile/Kugile_Demo.ttf",
            "/app/EagleHorizonP.ttf",
            "./EagleHorizonP.ttf"
        ]
        
        for font_path in font_paths:
            try:
                if os.path.exists(font_path):
                    title_font = ImageFont.truetype(font_path, 120)  # Increased font size for better visibility
                    logger.info(f"Loaded title font from {font_path} with size 120")
                    break
            except Exception as e:
                logger.warning(f"Could not load title font from {font_path}: {e}")
                continue
        
        font_paths = [
            # ./bidena-trial/Bidentrial.otf, 
            "/app/RusticRoadway.otf",
            "./RusticRoadway.otf"
        ]
        
        for font_path in font_paths:
            try:
                if os.path.exists(font_path):
                    text_font = ImageFont.truetype(font_path, 90)  # Increased font size further for better readability
                    logger.info(f"Loaded text font from {font_path} with size 120")
                    break
            except Exception as e:
                logger.warning(f"Could not load text font from {font_path}: {e}")
                continue
        
        # Use default font if custom fonts couldn't be loaded
        if title_font is None:
            try:
                # Try to create larger default font
                title_font = ImageFont.load_default()
                logger.info("Using default font for title")
            except:
                title_font = ImageFont.load_default()
                
        if text_font is None:
            try:
                # Try to create larger default font
                text_font = ImageFont.load_default()
                logger.info("Using default font for text")
            except:
                text_font = ImageFont.load_default()
        
        # Colors - vintage and deeper tones
        title_color = (25, 20, 15)      # Deep dark brown for vintage feel
        text_color = (45, 35, 25)       # Warm dark brown for better vintage readability  
        accent_color = (85, 70, 55)     # Vintage brown accent
        
        # Draw title (adjusted coordinates for high-res)
        title = day_name.title()
        title_bbox = draw.textbbox((0, 0), title, font=title_font)
        title_width = title_bbox[2] - title_bbox[0]
        title_x = (high_res_width - title_width) // 2
        title_y = 200  # Doubled for high-res
        
        draw.text((title_x, title_y), title, fill=title_color, font=title_font)
        
        # Draw decorative line under title (perfectly centered and proportional to title width)
        line_y = title_y + title_bbox[3] - title_bbox[1] + 40
        line_width = int(title_width * 1.2)  # Make line 20% wider than title
        line_start_x = (high_res_width - line_width) // 2  # Center the line same as title
        line_end_x = line_start_x + line_width
        draw.rectangle([line_start_x, line_y, line_end_x, line_y + 6], 
                      fill=accent_color)
        
        # Wrap and draw description text (adjusted for high-res with better spacing and centering)
        words = description.split()
        lines = []
        current_line = []
        max_width = high_res_width - 600  # Increased margins (300px on each side when scaled down)
        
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
        
        # Calculate total text block height for vertical centering
        line_height = 150      # Increased line height for more spacing between lines
        total_text_height = len(lines) * line_height
        
        # Calculate available space between title and date
        title_bottom = line_y + 100  # Space after decorative line
        date_top = high_res_height - 300  # Space before date
        available_height = date_top - title_bottom
        
        # Center the text block vertically in the available space
        text_start_y = title_bottom + (available_height - total_text_height) // 2
        text_y = text_start_y
        
        # Draw description text (centered horizontally and vertically)
        for line in lines:
            if text_y + line_height > date_top:  # Stop if would overlap with date
                break
            
            # Center each line of text horizontally
            line_bbox = draw.textbbox((0, 0), line, font=text_font)
            line_width = line_bbox[2] - line_bbox[0]
            line_x = (high_res_width - line_width) // 2
            
            draw.text((line_x, text_y), line, fill=text_color, font=text_font)
            text_y += line_height
        
        # Add date at the bottom (adjusted for high-res)
        date_str = datetime.now().strftime("%B %d, %Y")
        date_bbox = draw.textbbox((0, 0), date_str, font=text_font)
        date_width = date_bbox[2] - date_bbox[0]
        date_x = (high_res_width - date_width) // 2
        date_y = high_res_height - 160  # Doubled margin
        
        draw.text((date_x, date_y), date_str, fill=accent_color, font=text_font)
        
        # Resize back to original size for sharp output
        img_resized = img.resize((canvas_width, canvas_height), Image.LANCZOS)
        
        return np.array(img_resized)
    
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
            response = requests.post(self.imgbb_upload_url, data=data, timeout=120)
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
    
    def generate_cover_prompt(self, descriptions: List[str], cover_type: str = "front") -> str:
        """
        Generate a prompt for AI cover generation using Gemini.
        
        Args:
            descriptions: List of day descriptions from the photobook
            cover_type: "front" or "back" cover
            
        Returns:
            Generated prompt for the cover
        """
        if not self.gemini_client:
            # Fallback prompt if Gemini is not available
            combined_desc = " ".join(descriptions)
            return f"Photobook {cover_type.title()} Cover Page, full page artwork with no borders or background gaps. Theme: Travel memories featuring {combined_desc[:100]}... Ultra-detailed, cinematic, realistic composition, professional photobook cover design, no watermark."
        
        try:
            # Combine all descriptions
            all_descriptions = "\n".join(descriptions)
            
            prompt_instruction = f"""
            Based on the following photobook descriptions, generate a creative and visually appealing prompt for Pollinations.ai to create a {cover_type} cover for this photobook.

            Photobook descriptions:
            {all_descriptions}

            STRICT REQUIREMENTS for the {cover_type} cover prompt:

            For FRONT COVER:
            - Start with: "Photobook Front Cover Page, full page artwork with no borders or background gaps."
            - Theme: Extract main location/activity from descriptions
            - Visual elements: Describe key scenes from the travel descriptions
            - Title: Extract destination name or main theme for the title text
            - Date: Only add date if mentioned in descriptions, format as "Month Year"
            - Include: "Include elegant, stylish title text: '[TITLE]' at the top center in calligraphic white font."
            - If date found: "Below the title, add the date: '[DATE]' in smaller elegant typography."
            - End with: "Ultra-detailed, cinematic, realistic composition, professional photobook cover design, no watermark no extra text no barcode below the front cover page."

            For BACK COVER:
            - Start with: "Photobook Back Cover Page, full page artwork with no borders or background gaps."
            - Theme: Same as front cover
            - Visual elements: Complementary scenes (panoramic views, sunset scenes, etc.)
            - Include: "Minimal distractions, professional photobook cover design."
            - Include: "Leave subtle empty space at the bottom for barcode or notes."
            - End with: "Ultra-detailed, cinematic, realistic composition, no watermark"

            IMPORTANT: Generate ONLY the prompt text exactly as specified above. Do not add any explanations or extra text.
            """
            
            response = self.gemini_client.generate_content(prompt_instruction)
            generated_prompt = response.text.strip()
            
            logger.info(f"Generated {cover_type} cover prompt: {generated_prompt[:100]}...")
            return generated_prompt
            
        except Exception as e:
            logger.error(f"Error generating cover prompt with Gemini: {str(e)}")
            # Fallback prompt
            return f"Photobook {cover_type.title()} Cover Page, full page artwork with no borders or background gaps. Theme: Travel memories. Ultra-detailed, cinematic, realistic composition, professional photobook cover design, no watermark."
    
    def generate_ai_cover(self, prompt: str, cover_type: str = "front") -> Optional[str]:
        """
        Generate cover image using Pollinations.ai API with fallback to default covers.
        
        Args:
            prompt: Text prompt for image generation
            cover_type: "front" or "back" cover
            
        Returns:
            URL of generated image or fallback default cover URL
        """
        try:
            # Use canvas dimensions for cover generation
            width = self.collage_generator.canvas_width
            height = self.collage_generator.canvas_height
            
            # Pollinations.ai URL with query parameters
            import urllib.parse
            encoded_prompt = urllib.parse.quote(prompt)
            pollinations_url = f"{self.pollinations_url}/{encoded_prompt}?width={width}&height={height}&model=flux&nologo=true&private=false&enhance=true"
            
            logger.info(f"Generating {cover_type} cover with Pollinations.ai...")
            logger.info(f"URL: {pollinations_url}")
            
            # Download the generated image
            response = requests.get(pollinations_url, timeout=120, stream=True)
            response.raise_for_status()
            
            # Convert to numpy array
            image = Image.open(io.BytesIO(response.content))
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            cover_image = np.array(image)
            
            # Upload to ImgBB for consistency
            filename = f"photobook_{cover_type}_cover"
            imgbb_url = self.upload_to_imgbb(cover_image, filename)
            
            if imgbb_url:
                logger.info(f"Generated {cover_type} cover uploaded to ImgBB: {imgbb_url}")
                return imgbb_url
            else:
                logger.warning(f"Failed to upload {cover_type} cover to ImgBB, returning direct URL")
                return pollinations_url
                
        except Exception as e:
            logger.error(f"Error generating AI cover with Pollinations.ai: {str(e)}")
            logger.info(f"Using fallback default {cover_type} cover...")
            
            # Return appropriate default cover based on type
            if cover_type.lower() == "front":
                logger.info(f"Using default front cover: {self.default_front_cover_url}")
                return self.default_front_cover_url
            else:
                logger.info(f"Using default back cover: {self.default_back_cover_url}")
                return self.default_back_cover_url
    
    def download_and_cache_image(self, url: str) -> Optional[Image.Image]:
        """
        Download image with caching to avoid multiple downloads of the same URL.
        
        Args:
            url: Image URL to download
            
        Returns:
            PIL Image object or None if failed
        """
        # Check if already cached
        if url in self.image_cache:
            logger.debug(f"Using cached image for {url}")
            return self.image_cache[url]
        
        try:
            response = requests.get(url, timeout=120, stream=True)
            response.raise_for_status()
            
            image = Image.open(io.BytesIO(response.content))
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Cache the image
            self.image_cache[url] = image
            logger.debug(f"Downloaded and cached image from {url}")
            return image
            
        except Exception as e:
            logger.error(f"Failed to download and cache image from {url}: {str(e)}")
            return None

    def clear_image_cache(self):
        """Clear the image cache to free memory"""
        self.image_cache.clear()
        logger.info("Image cache cleared")

    def download_and_convert_image(self, url: str) -> Optional[np.ndarray]:
        """
        Download image from URL and convert to numpy array using cache.
        
        Args:
            url: Image URL to download
            
        Returns:
            Image as numpy array or None if failed
        """
        try:
            # Use cached download method
            image = self.download_and_cache_image(url)
            if image is None:
                return None
            
            return np.array(image)
            
        except Exception as e:
            logger.error(f"Failed to convert cached image from {url}: {str(e)}")
            return None
    
    def resize_cover_to_canvas(self, image_array: np.ndarray) -> np.ndarray:
        """
        Resize cover image to match canvas dimensions.
        
        Args:
            image_array: Original cover image as numpy array
            
        Returns:
            Resized cover image matching canvas dimensions
        """
        try:
            target_width = self.collage_generator.canvas_width
            target_height = self.collage_generator.canvas_height
            
            # Convert to PIL for resizing
            pil_image = Image.fromarray(image_array.astype(np.uint8))
            
            # Resize to target dimensions using high-quality resampling
            resized_pil = pil_image.resize((target_width, target_height), Image.Resampling.LANCZOS)
            
            return np.array(resized_pil)
            
        except Exception as e:
            logger.error(f"Error resizing cover image: {str(e)}")
            return image_array  # Return original if resize fails
    
    def create_blank_page(self) -> Optional[str]:
        """
        Create a blank white page with same dimensions as canvas and upload to ImgBB.
        
        Returns:
            URL of uploaded blank page or None if failed
        """
        try:
            # Create a white canvas
            width = self.collage_generator.canvas_width
            height = self.collage_generator.canvas_height
            
            blank_image = np.full((height, width, 3), (240, 236, 220), dtype=np.uint8)  # Deep creamy background
            
            # Upload to ImgBB
            filename = "blank_page"
            blank_url = self.upload_to_imgbb(blank_image, filename)
            
            if blank_url:
                logger.info(f"Blank page created and uploaded: {blank_url}")
                return blank_url
            else:
                logger.error("Failed to upload blank page")
                return None
                
        except Exception as e:
            logger.error(f"Error creating blank page: {str(e)}")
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
            
            # Step 2: Pre-download all images once to avoid multiple downloads
            if not day_data.image_urls:
                logger.info(f"No images to process for {day_name}")
                return results
            
            logger.info(f"Pre-downloading {len(day_data.image_urls)} images for {day_name}")
            downloaded_images = []
            valid_urls = []
            
            for i, url in enumerate(day_data.image_urls, 1):
                logger.info(f"Downloading {i}/{len(day_data.image_urls)}: {url}")
                pil_image = self.download_and_cache_image(url)
                if pil_image is not None:
                    downloaded_images.append(pil_image)
                    valid_urls.append(url)
                    logger.info(f"  → Downloaded successfully")
                else:
                    downloaded_images.append(None)
                    logger.warning(f"  → Failed to download")
            
            # Filter out None images for further processing
            filtered_data = [(url, img) for url, img in zip(day_data.image_urls, downloaded_images) if img is not None]
            if not filtered_data:
                logger.info(f"No images could be downloaded for {day_name}")
                return results
            
            filtered_urls, filtered_images = zip(*filtered_data)
            filtered_urls = list(filtered_urls)
            filtered_images = list(filtered_images)
            
            logger.info(f"Successfully downloaded {len(filtered_images)}/{len(day_data.image_urls)} images")
            
            # Step 3: Apply filtering based on configuration (TODO: implement filtering with cached images)
            if self.config.enable_blur_detection or self.config.enable_similarity_removal:
                logger.info(f"Filtering images for {day_name} (blur: {self.config.enable_blur_detection}, similarity: {self.config.enable_similarity_removal})")
                # For now, use original filtering method as fallback
                filter_results = self.filter_service.filter_images(
                    filtered_urls, 
                    keep_best_quality=True
                )
                final_urls = filter_results['filtered_urls']
                
                # Map filtered URLs back to cached images
                final_images = []
                for url in final_urls:
                    if url in self.image_cache:
                        final_images.append(self.image_cache[url])
                    else:
                        logger.warning(f"Filtered URL {url} not found in cache")
                        final_images.append(None)
                
                results['processing_stats']['filtering'] = filter_results['statistics']
                logger.info(f"Filtered {len(filtered_urls)} -> {len(final_urls)} images")
            else:
                logger.info(f"Skipping filtering for {day_name} (disabled in configuration)")
                final_urls = filtered_urls
                final_images = filtered_images
                results['processing_stats']['filtering'] = {
                    'original_count': len(day_data.image_urls),
                    'filtered_count': len(final_urls),
                    'removed_count': 0,
                    'blur_removed': 0,
                    'similarity_removed': 0
                }
            
            if not final_urls:
                logger.info(f"No images remaining after filtering for {day_name}")
                return results
            
            # Step 4: Cluster images using cached images
            logger.info(f"Clustering {len(final_urls)} images for {day_name}")
            clusters = self.clustering_service.cluster_images_from_cache(
                final_urls,
                final_images,
                max_clusters=6,
                min_cluster_size=1,  # Allow single image clusters
                prefer_method="silhouette"
            )
            
            results['processing_stats']['clustering'] = {
                'num_clusters': len(clusters),
                'cluster_sizes': {k: len(v) for k, v in clusters.items()}
            }
            
            logger.info(f"Created {len(clusters)} clusters for {day_name}")
            
            # Step 5: Create collages for each cluster using cached images
            collage_urls = []
            
            for cluster_idx, (cluster_name, cluster_urls) in enumerate(clusters.items()):
                logger.info(f"Processing cluster {cluster_name} with {len(cluster_urls)} images")
                
                try:
                    # Get cached images for this cluster
                    cluster_images = []
                    for url in cluster_urls:
                        if url in self.image_cache:
                            cluster_images.append(self.image_cache[url])
                        else:
                            logger.warning(f"Cluster URL {url} not found in cache")
                            cluster_images.append(None)
                    
                    if len(cluster_urls) == 1:
                        # Single image - create collage with just one image
                        logger.info(f"Creating single image collage for cluster {cluster_name}")
                        single_collage = self.collage_generator.create_collage_from_images(
                            image_urls=cluster_urls,
                            images=cluster_images,
                            size_strategy="balanced",
                            bg_color=(240, 236, 220),  # Deep creamy background to match description pages
                            border_color=(255, 255, 255)
                        )
                        filename = f"{day_name}_cluster_{cluster_idx}_single"
                        single_url = self.upload_to_imgbb(single_collage, filename)
                        if single_url:
                            collage_urls.append(single_url)
                            logger.info(f"Single image collage uploaded: {single_url}")
                    else:
                        # Multiple images - create collage
                        collage = self.collage_generator.create_collage_from_images(
                            image_urls=cluster_urls,
                            images=cluster_images,
                            size_strategy="balanced",
                            bg_color=(240, 236, 220),  # Deep creamy background to match description pages
                            border_color=(255, 255, 255)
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
            
            # Clear cache for this day to free memory (optional)
            # self.clear_image_cache()
            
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
            # Step 1: Generate AI covers
            logger.info("Generating AI covers...")
            all_descriptions = [day_data.description for day_data in request_data.days.values()]
            
            # Generate front cover
            front_cover_url = None
            back_cover_url = None
            
            if self.gemini_client and all_descriptions:
                logger.info("Generating front cover...")
                front_prompt = self.generate_cover_prompt(all_descriptions, "front")
                front_cover_url = self.generate_ai_cover(front_prompt, "front")
                
                logger.info("Generating back cover...")
                back_prompt = self.generate_cover_prompt(all_descriptions, "back")
                back_cover_url = self.generate_ai_cover(back_prompt, "back")
            else:
                logger.warning("Skipping AI cover generation - Gemini not available or no descriptions")
                logger.info("Using default covers...")
                front_cover_url = self.default_front_cover_url
                back_cover_url = self.default_back_cover_url
            
            # Ensure we always have cover URLs (fallback safety)
            if not front_cover_url:
                logger.warning("Front cover generation failed, using default front cover")
                front_cover_url = self.default_front_cover_url
                
            if not back_cover_url:
                logger.warning("Back cover generation failed, using default back cover")
                back_cover_url = self.default_back_cover_url
            
            # Step 2: Process each day
            day_results: Dict[str, List[str]] = OrderedDict()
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
            
            # Step 3: Add covers to the beginning and end, and handle odd image count
            if front_cover_url:
                logger.info(f"Front cover added: {front_cover_url}")

            # Count total images (excluding covers)
            total_images = sum(len(urls) for day_name, urls in day_results.items())
            
            logger.info(f"Total images (excluding covers): {total_images}")
            
            # If total images is odd, add a blank page to the last day
            if total_images % 2 == 1:
                logger.info("Total images is odd, adding blank page...")
                blank_page_url = self.create_blank_page()
                
                if blank_page_url:
                    # Find the last day and add blank page to it
                    # Get all day names in order
                    regular_days = list(day_results.keys())
                    
                    if regular_days:
                        last_day = regular_days[-1]  # Get the last day from the list
                        logger.info(f"Regular days found: {regular_days}")
                        logger.info(f"Last day identified: {last_day}")
                        
                        day_results[last_day].append(blank_page_url)
                        logger.info(f"Blank page added to {last_day}: {blank_page_url}")
                        logger.info(f"Total images in {last_day} after adding blank: {len(day_results[last_day])}")
                    else:
                        logger.warning("No regular days found to add blank page to")

            if back_cover_url:
                logger.info(f"Back cover added: {back_cover_url}")
            
            # Format response according to requested structure
            formatted_days = []
            for day_name, page_urls in day_results.items():
                formatted_days.append({
                    "name": day_name,
                    "page_urls": page_urls
                })
            
            results = {
                "Front Cover": front_cover_url,
                "days": formatted_days,
                "Back_cover": back_cover_url
            }

            return PhotobookResponse(
                status="success",
                message=f"Successfully processed {len(request_data.days)} days with covers",
                results=results,
                processing_stats=processing_stats
            )
            
        except Exception as e:
            logger.error(f"Error processing photobook: {str(e)}")
            logger.error(traceback.format_exc())
            
            return PhotobookResponse(
                status="error",
                message=f"Failed to process photobook: {str(e)}"
            )
        finally:
            # Clear image cache after processing to free memory
            logger.info("Clearing image cache to free memory")
            self.clear_image_cache()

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

@app.get("/config", response_model=ConfigResponse)
async def get_config():
    """
    Get current photobook processing configuration.
    """
    try:
        service = get_photobook_service()
        return ConfigResponse(
            status="success",
            message="Current configuration retrieved",
            current_config=service.config
        )
    except Exception as e:
        logger.error(f"Error getting configuration: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting configuration: {str(e)}")

@app.post("/config", response_model=ConfigResponse)
async def update_config(config: PhotobookConfig):
    """
    Update photobook processing configuration.
    
    Features that can be enabled/disabled:
    - enable_blur_detection: Remove blurry images
    - enable_similarity_removal: Remove similar/duplicate images  
    - enable_saliency_crop: Use saliency-based cropping in collages
    """
    try:
        service = get_photobook_service()
        
        # Update configuration
        service.config = config
        
        # Reinitialize collage generator with new saliency setting
        logger.info("Reinitializing TreemapCollageGenerator with new configuration...")
        service.collage_generator = TreemapCollageGenerator(
            canvas_width=1200,
            canvas_height=1600,
            spacing=4,
            border_size=2,
            enable_saliency_crop=config.enable_saliency_crop
        )
        logger.info("TreemapCollageGenerator reinitialized successfully")
        
        return ConfigResponse(
            status="success",
            message="Configuration updated successfully",
            current_config=service.config
        )
    except Exception as e:
        logger.error(f"Error updating configuration: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error updating configuration: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get('PORT', 8080)), log_level="info")