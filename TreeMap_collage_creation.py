import io
import math
import requests
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Rectangle:
    """Represents a rectangle with position and size for treemap layout"""
    x: int
    y: int
    width: int
    height: int
    image_index: int = -1
    
    @property
    def area(self) -> int:
        """Calculate rectangle area"""
        return self.width * self.height
    
    @property
    def right(self) -> int:
        """Get right edge x-coordinate"""
        return self.x + self.width
    
    @property
    def bottom(self) -> int:
        """Get bottom edge y-coordinate"""
        return self.y + self.height


class TreemapCollageGenerator:
    """
    A service class for generating treemap-style collages from image URLs.
    Treemap layout provides full canvas coverage with no gaps.
    """
    
    def __init__(self, canvas_width: int, canvas_height: int, 
                 spacing: int = 3, border_size: int = 2):
        """
        Initialize the treemap collage generator.
        
        Args:
            canvas_width: Target canvas width in pixels
            canvas_height: Target canvas height in pixels
            spacing: Space between image tiles in pixels
            border_size: Border width around each image in pixels
        """
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.spacing = spacing
        self.border_size = border_size
        self.rectangles: List[Rectangle] = []
    
    def download_image(self, url: str, timeout: int = 30) -> Optional[np.ndarray]:
        """
        Download and load image from URL.
        
        Args:
            url: Image URL to download
            timeout: Request timeout in seconds
            
        Returns:
            Image as numpy array or None if failed
        """
        try:
            response = requests.get(url, timeout=timeout, stream=True)
            response.raise_for_status()
            
            # Load image from response content
            image = Image.open(io.BytesIO(response.content))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            return np.array(image)
            
        except Exception as e:
            print(f"Failed to download image from {url}: {str(e)}")
            return None
    
    def get_image_aspect_ratios(self, image_urls: List[str]) -> List[float]:
        """
        Get aspect ratios of images from URLs.
        
        Args:
            image_urls: List of image URLs
            
        Returns:
            List of aspect ratios (width/height)
        """
        aspect_ratios = []
        
        for url in image_urls:
            try:
                # Download image to get dimensions
                img_array = self.download_image(url)
                if img_array is not None:
                    h, w = img_array.shape[:2]
                    aspect_ratios.append(w / h)
                else:
                    aspect_ratios.append(1.0)  # Default square aspect ratio
            except Exception as e:
                print(f"Error getting aspect ratio for {url}: {str(e)}")
                aspect_ratios.append(1.0)  # Default fallback
        
        return aspect_ratios
    
    def _treemap_split(self, weights: List[float], x: int, y: int, w: int, h: int, 
                      horizontal_first: Optional[bool] = None) -> List[Tuple[int, int, int, int]]:
        """
        Recursively split canvas area using treemap algorithm.
        This creates a slice-and-dice treemap that fills the region exactly.
        
        Args:
            weights: List of relative weights for each rectangle
            x, y: Top-left corner of current region
            w, h: Width and height of current region
            horizontal_first: Whether to split horizontally first
            
        Returns:
            List of (x, y, width, height) tuples for rectangles
        """
        if not weights:
            return []
        
        # Base case: single rectangle fills entire region
        if len(weights) == 1:
            return [(int(x), int(y), int(w), int(h))]
        
        # Calculate total weight
        total = float(sum(weights))
        if total <= 0:
            # Fallback to equal weights if all weights are zero
            weights = [1.0 for _ in weights]
            total = float(len(weights))
        
        # Determine split orientation based on aspect ratio if not specified
        if horizontal_first is None:
            horizontal_first = (w >= h)
        
        # Partition weights into two groups with sums as equal as possible
        half = total / 2.0
        acc = 0.0
        split_index = 0
        
        for i, weight in enumerate(weights):
            if acc + weight > half and i > 0:
                split_index = i
                break
            acc += weight
            split_index = i + 1
        
        # Split weights into left/right or top/bottom groups
        left_weights = weights[:split_index]
        right_weights = weights[split_index:]
        sum_left = sum(left_weights)
        sum_right = sum(right_weights)
        
        if horizontal_first:
            # Vertical split (divide into left and right regions)
            gap = self.spacing
            split_width = 0 if total == 0 else int(round((w - gap) * (sum_left / total)))
            
            # Recursively split left region
            left_rects = self._treemap_split(left_weights, x, y, split_width, h, not horizontal_first)
            # Recursively split right region
            right_rects = self._treemap_split(right_weights, x + split_width + gap, y, 
                                            w - split_width - gap, h, not horizontal_first)
            
            return left_rects + right_rects
        else:
            # Horizontal split (divide into top and bottom regions)
            gap = self.spacing
            split_height = 0 if total == 0 else int(round((h - gap) * (sum_left / total)))
            
            # Recursively split top region
            top_rects = self._treemap_split(left_weights, x, y, w, split_height, not horizontal_first)
            # Recursively split bottom region
            bottom_rects = self._treemap_split(right_weights, x, y + split_height + gap, 
                                             w, h - split_height - gap, not horizontal_first)
            
            return top_rects + bottom_rects
    
    def generate_treemap_layout(self, num_images: int, size_strategy: str = "hierarchy", 
                               last_tile_boost: float = 1.25) -> bool:
        """
        Generate rectangles that tile the canvas using treemap algorithm.
        
        Args:
            num_images: Number of images to arrange
            size_strategy: Strategy for determining relative sizes ("hierarchy", "balanced", "equal")
            last_tile_boost: Multiplier to boost smallest tile size (prevents overly thin slices)
            
        Returns:
            True if layout generation successful
        """
        if num_images <= 0:
            self.rectangles = []
            return True
        
        # Calculate weights based on strategy
        if size_strategy == "hierarchy":
            # Decreasing weights: largest to smallest
            weights = list(range(num_images, 0, -1))
        elif size_strategy == "balanced":
            # Slight variation in weights
            base_weight = 1.0
            variation = [1.1, 0.9, 1.0, 0.8, 1.2] * (num_images // 5 + 1)
            weights = [base_weight * variation[i] for i in range(num_images)]
        else:  # equal
            # Equal weights for all images
            weights = [1.0] * num_images
        
        # Smooth very small tiles to avoid overly thin rectangles
        if len(weights) > 1:
            avg_weight = sum(weights) / len(weights)
            # Boost bottom quartile of weights
            small_indices = sorted(range(len(weights)), key=lambda i: weights[i])[:max(1, len(weights)//4)]
            for i in small_indices:
                weights[i] = max(weights[i], 0.6 * avg_weight)
            
            # Additional boost for the smallest tile
            smallest_index = min(range(len(weights)), key=lambda i: weights[i])
            weights[smallest_index] *= last_tile_boost
        
        # Calculate canvas area excluding borders
        canvas_x = self.spacing
        canvas_y = self.spacing
        canvas_w = self.canvas_width - 2 * self.spacing
        canvas_h = self.canvas_height - 2 * self.spacing
        
        # Generate rectangle layout using treemap algorithm
        rect_data = self._treemap_split(weights, canvas_x, canvas_y, canvas_w, canvas_h)
        
        # Create Rectangle objects
        self.rectangles = []
        for i, (x, y, w, h) in enumerate(rect_data):
            rect = Rectangle(x, y, max(1, w), max(1, h), i)
            self.rectangles.append(rect)
        
        return True
    
    def _saliency_center(self, img_rgb: np.ndarray) -> Tuple[float, float]:
        """
        Calculate approximate saliency center using gradient magnitude.
        This helps determine the most interesting part of the image for cropping.
        
        Args:
            img_rgb: RGB image as numpy array
            
        Returns:
            (center_x, center_y) coordinates of saliency center
        """
        # Convert to grayscale
        gray = (0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]).astype(np.float32)
        
        # Calculate gradient magnitude
        grad_y, grad_x = np.gradient(gray)
        magnitude = np.sqrt(grad_x * grad_x + grad_y * grad_y) + 1e-6
        
        # Calculate weighted centroid
        total_mag = float(magnitude.sum())
        h, w = gray.shape
        
        if total_mag <= 0:
            return w / 2.0, h / 2.0  # Return center if no gradients
        
        x_coords = np.arange(w, dtype=np.float32)
        y_coords = np.arange(h, dtype=np.float32)
        
        center_x = float((magnitude.sum(axis=0) * x_coords).sum() / total_mag)
        center_y = float((magnitude.sum(axis=1) * y_coords).sum() / total_mag)
        
        return center_x, center_y
    
    def _resize_and_crop(self, img_rgb: np.ndarray, target_w: int, target_h: int, 
                        crop_focus: str = "saliency", saliency_blend: float = 0.5, 
                        edge_avoid: float = 0.12) -> np.ndarray:
        """
        Resize image with cover fit and intelligent cropping.
        
        Args:
            img_rgb: Source image as RGB numpy array
            target_w: Target width
            target_h: Target height
            crop_focus: Cropping strategy ("saliency" or "center")
            saliency_blend: How much to blend saliency with center (0.0 to 1.0)
            edge_avoid: Fraction of dimension considered too close to edge
            
        Returns:
            Resized and cropped image
        """
        if target_w <= 0 or target_h <= 0:
            return np.zeros((max(1, target_h), max(1, target_w), 3), dtype=np.uint8)
        
        h, w = img_rgb.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # Calculate scale to cover target dimensions
        scale = max(target_w / w, target_h / h)
        new_w = max(1, int(math.ceil(w * scale)))
        new_h = max(1, int(math.ceil(h * scale)))
        
        # Resize image
        pil_img = Image.fromarray(img_rgb)
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Determine crop center
        center_x = new_w / 2.0
        center_y = new_h / 2.0
        
        if crop_focus == "saliency":
            # Calculate saliency-based center
            saliency_x, saliency_y = self._saliency_center(np.array(pil_img))
            
            # If saliency center is too close to edges, blend with image center
            min_dim = float(min(new_w, new_h))
            is_too_close_to_edge = (min(saliency_x, new_w - saliency_x, saliency_y, new_h - saliency_y) < edge_avoid * min_dim)
            
            blend_factor = saliency_blend * (0.5 if is_too_close_to_edge else 1.0)
            center_x = (1 - blend_factor) * center_x + blend_factor * saliency_x
            center_y = (1 - blend_factor) * center_y + blend_factor * saliency_y
        
        # Calculate crop bounds
        left = int(max(0, min(center_x - target_w / 2.0, new_w - target_w)))
        top = int(max(0, min(center_y - target_h / 2.0, new_h - target_h)))
        
        # Perform crop
        cropped = pil_img.crop((left, top, left + target_w, top + target_h))
        
        return np.array(cropped, dtype=np.uint8)
    
    def create_single_image_collage(self, image_url: str, 
                                  bg_color: Tuple[int, int, int] = (240, 236, 220),  # Deep creamy background
                                  border_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """
        Create a collage for a single image, placing it in the center with background and border.
        
        Args:
            image_url: URL of the single image
            bg_color: Background color as RGB tuple
            border_color: Border color as RGB tuple
            
        Returns:
            Single image collage as numpy array
        """
        # Download the image
        img_array = self.download_image(image_url)
        if img_array is None:
            # Return a blank canvas if image download fails
            return np.full((self.canvas_height, self.canvas_width, 3), bg_color, dtype=np.uint8)
        
        # Create canvas with background
        collage = np.full((self.canvas_height, self.canvas_width, 3), bg_color, dtype=np.uint8)
        
        # Calculate maximum size while maintaining aspect ratio and leaving margins
        margin = max(self.spacing * 4, 40)  # Minimum margin
        max_width = self.canvas_width - 2 * margin
        max_height = self.canvas_height - 2 * margin
        
        h, w = img_array.shape[:2]
        aspect_ratio = w / h
        
        # Calculate target dimensions
        if max_width / max_height > aspect_ratio:
            # Height is the limiting factor
            target_height = max_height
            target_width = int(target_height * aspect_ratio)
        else:
            # Width is the limiting factor
            target_width = max_width
            target_height = int(target_width / aspect_ratio)
        
        # Resize image
        resized_img = self._resize_and_crop(img_array, target_width, target_height, crop_focus="center")
        
        # Add border if specified
        if self.border_size > 0:
            resized_img = self.add_border(resized_img, border_color, self.border_size)
            target_width += 2 * self.border_size
            target_height += 2 * self.border_size
        
        # Calculate position to center the image
        x_offset = (self.canvas_width - target_width) // 2
        y_offset = (self.canvas_height - target_height) // 2
        
        # Place image on canvas
        collage[y_offset:y_offset + target_height, x_offset:x_offset + target_width] = resized_img
        
        return collage
    
    def add_border(self, img_array: np.ndarray, border_color: Tuple[int, int, int], 
                   thickness: int) -> np.ndarray:
        """
        Add border around image.
        
        Args:
            img_array: Image as numpy array
            border_color: RGB color tuple for border
            thickness: Border thickness in pixels
            
        Returns:
            Image with border added
        """
        if thickness <= 0:
            return img_array
        
        h, w = img_array.shape[:2]
        new_w = w + 2 * thickness
        new_h = h + 2 * thickness
        
        # Create border image
        border_img = Image.new("RGB", (new_w, new_h), border_color)
        
        # Paste original image onto border
        img_pil = Image.fromarray(img_array, "RGB")
        border_img.paste(img_pil, (thickness, thickness))
        
        return np.array(border_img)
    
    def create_collage(self, image_urls: List[str], 
                      size_strategy: str = "hierarchy",
                      bg_color: Tuple[int, int, int] = (240, 236, 220),  # Deep creamy background
                      border_color: Tuple[int, int, int] = (255, 255, 255),
                      crop_focus: str = "saliency",
                      saliency_blend: float = 0.6,
                      edge_avoid: float = 0.12,
                      treemap_boost: float = 1.25) -> np.ndarray:
        """
        Create a treemap collage from list of image URLs.
        
        Args:
            image_urls: List of image URLs to include in collage
            size_strategy: Layout strategy ("hierarchy", "balanced", "equal")
            bg_color: Background color as RGB tuple
            border_color: Border color as RGB tuple  
            crop_focus: Cropping strategy ("saliency" or "center")
            saliency_blend: Blend factor for saliency-based cropping (0.0 to 1.0)
            edge_avoid: Edge avoidance factor for cropping (0.0 to 1.0)
            treemap_boost: Boost factor for smallest tiles
            
        Returns:
            Collage as numpy array
            
        Raises:
            ValueError: If no valid images found
            RuntimeError: If layout generation fails
        """
        if not image_urls:
            raise ValueError("No image URLs provided")
        
        num_images = len(image_urls)
        print(f"Creating treemap collage with {num_images} images...")
        
        # Generate treemap layout
        success = self.generate_treemap_layout(num_images, size_strategy, treemap_boost)
        if not success:
            raise RuntimeError("Failed to generate treemap layout")
        
        # Create canvas
        collage = np.full((self.canvas_height, self.canvas_width, 3), bg_color, dtype=np.uint8)
        
        # Download and process images
        processed_images = []
        for i, url in enumerate(image_urls):
            img_array = self.download_image(url)
            if img_array is not None:
                processed_images.append((i, img_array))
            else:
                print(f"Skipping failed image download: {url}")
        
        if not processed_images:
            raise ValueError("No images could be downloaded successfully")
        
        # Place images in layout
        for img_index, img_array in processed_images:
            if img_index < len(self.rectangles):
                rect = self.rectangles[img_index]
                
                # Calculate target dimensions (accounting for border)
                target_w = max(1, rect.width - 2 * self.border_size)
                target_h = max(1, rect.height - 2 * self.border_size)
                
                # Resize and crop image to fit rectangle
                fitted_img = self._resize_and_crop(
                    img_array, target_w, target_h, 
                    crop_focus=crop_focus, 
                    saliency_blend=saliency_blend, 
                    edge_avoid=edge_avoid
                )
                
                # Add border
                img_with_border = self.add_border(fitted_img, border_color, self.border_size)
                
                # Place in collage (with bounds checking)
                img_h, img_w = img_with_border.shape[:2]
                end_y = min(rect.y + img_h, self.canvas_height)
                end_x = min(rect.x + img_w, self.canvas_width)
                
                collage[rect.y:end_y, rect.x:end_x] = img_with_border[:end_y-rect.y, :end_x-rect.x]
        
        # Calculate and display statistics
        total_image_area = sum(r.area for r in self.rectangles)
        canvas_area = self.canvas_width * self.canvas_height
        utilization = (total_image_area / canvas_area) * 100
        print(f"Treemap collage complete! Canvas utilization: {utilization:.1f}%")
        
        return collage
    
    def save_collage(self, collage: np.ndarray, output_path: str, quality: int = 95):
        """
        Save collage to file.
        
        Args:
            collage: Collage as numpy array
            output_path: Output file path
            quality: JPEG quality (1-100)
        """
        img = Image.fromarray(collage)
        
        if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
        else:
            img.save(output_path)
        
        print(f"Collage saved to: {output_path}")


# Example usage and testing
def test_treemap_collage():
    """Test the treemap collage generator with sample images"""
    
    # Sample image URLs (replace with actual URLs)
    test_urls = [
        "https://i.ibb.co/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg",
        "https://i.ibb.co/xSfnm3pD/edgar-n-KC772-R-qog-unsplash.jpg",
        # "https://i.ibb.co/Mkts0K1s/fernando-alvarez-rodriguez-M7-Gdd-Pq-Jowg-unsplash.jpg",
        # "https://i.ibb.co/wFzHfbg9/francesca-saraco-d-S27-XGg-Ry-Q-unsplash.jpg",
        # "https://i.ibb.co/sJdcz9z7/hans-jurgen-mager-Fbdr6g-XJBVY-unsplash.jpg",
        # "https://i.ibb.co/6RSTcZ0s/jack-anstey-XVoy-X7l9oc-Y-unsplash.jpg",
        # "https://i.ibb.co/2YPpnQjg/jonathan-gallegos-v-A2q0-Nro-U-unsplash.jpg",
    ]
    
    # Create generator
    generator = TreemapCollageGenerator(
        canvas_width=4000,
        canvas_height=6000,
        spacing=6,
        border_size=3
    )
    
    try:
        # Generate collage
        collage = generator.create_collage(
            image_urls=test_urls,
            size_strategy="hierarchy",
            bg_color=(178,190,181),
            border_color=(178,190,181),
            crop_focus="saliency",
            saliency_blend=0.6
        )
        
        # Save result
        generator.save_collage(collage, "test_treemap_collage.jpg")
        print("✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")


if __name__ == "__main__":
    test_treemap_collage()