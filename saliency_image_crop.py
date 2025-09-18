import cv2
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt
import io
import requests
from typing import Optional, Tuple, Union


class SaliencyCropper:
    def __init__(self):
        # Initialize different saliency detectors with fallback
        self.saliency_available = False
        self.spectral_saliency = None
        self.fine_grained_saliency = None
        
        try:
            # Try to initialize saliency detectors
            self.spectral_saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
            self.fine_grained_saliency = cv2.saliency.StaticSaliencyFineGrained_create()
            self.saliency_available = True
            print("Saliency detection initialized successfully")
        except AttributeError as e:
            print(f"Warning: OpenCV saliency module not available ({e})")
            print("Falling back to center cropping. Install opencv-contrib-python for saliency features.")
            self.saliency_available = False
    
    def is_saliency_available(self) -> bool:
        """Check if saliency detection is available"""
        return self.saliency_available
    
    def load_image_from_path(self, image_path):
        """Load and validate image from file path"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load with OpenCV
        cv_image = cv2.imread(image_path)
        if cv_image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Load with PIL for final cropping
        pil_image = Image.open(image_path)
        
        return cv_image, pil_image
    
    def load_image_from_array(self, image_array):
        """Load image from numpy array"""
        if image_array is None or image_array.size == 0:
            raise ValueError("Invalid image array provided")
        
        # Ensure array is in correct format
        if len(image_array.shape) != 3 or image_array.shape[2] != 3:
            raise ValueError("Image array must be RGB format with shape (H, W, 3)")
        
        # Convert RGB to BGR for OpenCV (OpenCV uses BGR)
        cv_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Create PIL image from array
        pil_image = Image.fromarray(image_array, 'RGB')
        
        return cv_image, pil_image
    
    def download_and_load_image(self, url: str, timeout: int = 30):
        """Download image from URL and prepare for processing"""
        try:
            response = requests.get(url, timeout=timeout, stream=True)
            response.raise_for_status()
            
            # Load image from response content
            pil_image = Image.open(io.BytesIO(response.content))
            
            # Convert to RGB if necessary
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Convert to numpy array and then to OpenCV format
            image_array = np.array(pil_image)
            cv_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            
            return cv_image, pil_image
            
        except Exception as e:
            print(f"Failed to download image from {url}: {str(e)}")
            return None, None
    
    def compute_saliency(self, image, method='spectral'):
        """Compute saliency map using specified method"""
        if not self.saliency_available:
            # Fallback: create a simple center-focused saliency map
            h, w = image.shape[:2]
            saliency_map = np.zeros((h, w), dtype=np.float32)
            
            # Create a gradient that's highest in the center
            center_x, center_y = w // 2, h // 2
            y, x = np.ogrid[:h, :w]
            distances = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            max_distance = np.sqrt(center_x**2 + center_y**2)
            saliency_map = 1.0 - (distances / max_distance)
            
            return saliency_map
        
        if method == 'spectral':
            detector = self.spectral_saliency
        else:
            detector = self.fine_grained_saliency
        
        success, saliency_map = detector.computeSaliency(image)
        
        if not success:
            raise RuntimeError("Failed to compute saliency map")
        
        return saliency_map
    
    def process_saliency_map(self, saliency_map, blur_kernel=(5, 5)):
        """Process and threshold the saliency map"""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(saliency_map, blur_kernel, 0)
        
        # Convert to 8-bit
        saliency_8bit = (blurred * 255).astype(np.uint8)
        
        # Apply Otsu's thresholding for automatic threshold selection
        _, thresholded = cv2.threshold(
            saliency_8bit, 0, 255, 
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        return thresholded
    
    def find_salient_regions(self, thresholded_map, min_area_ratio=0.01):
        """Find and filter salient regions"""
        # Find contours
        contours, _ = cv2.findContours(
            thresholded_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return None
        
        # Calculate minimum area threshold
        image_area = thresholded_map.shape[0] * thresholded_map.shape[1]
        min_area = image_area * min_area_ratio
        
        # Filter contours by area
        valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        
        if not valid_contours:
            return None
        
        # Return the largest valid contour
        return max(valid_contours, key=cv2.contourArea)
    
    def get_crop_bounds(self, contour, image_shape, padding_ratio=0.1, 
                       custom_size=None, crop_mode='auto'):
        """Get crop bounding box with various sizing options"""
        # Get bounding rectangle of salient region
        x, y, w, h = cv2.boundingRect(contour)
        
        if crop_mode == 'auto':
            # Original automatic behavior
            padding_x = int(w * padding_ratio)
            padding_y = int(h * padding_ratio)
            
            x1 = max(0, x - padding_x)
            y1 = max(0, y - padding_y)
            x2 = min(image_shape[1], x + w + padding_x)
            y2 = min(image_shape[0], y + h + padding_y)
            

        return x1, y1, x2, y2
    
    def crop_image_from_path(self, image_path, output_path=None, method='spectral', 
                           padding_ratio=0.1, min_area_ratio=0.01, show_process=False,
                           crop_mode='auto', custom_size=None):
        """
        Main cropping function for file-based images with multiple sizing options
        
        Args:
            crop_mode: 'auto', 'fixed_size', 'aspect_ratio', or 'square'
            custom_size: tuple (width, height) for sizing constraints
        """
        try:
            # Load image
            cv_image, pil_image = self.load_image_from_path(image_path)
            print(f"Loaded image: {cv_image.shape}")
            
            # Perform saliency cropping
            cropped_array = self._perform_saliency_crop(
                cv_image, pil_image, method, padding_ratio, 
                min_area_ratio, crop_mode, custom_size
            )
            
            if cropped_array is None:
                print("No significant salient regions found!")
                return None
            
            # Convert back to PIL for saving
            cropped_image = Image.fromarray(cropped_array, 'RGB')
            
            # Save the result
            if output_path is None:
                base_name = os.path.splitext(image_path)[0]
                output_path = f"{base_name}_saliency_cropped.jpg"
            
            cropped_image.save(output_path, quality=95)
            print(f"Cropped image saved to: {output_path}")
            
            # Show process visualization if requested
            if show_process:
                # Need to recompute for visualization
                saliency_map = self.compute_saliency(cv_image, method)
                thresholded = self.process_saliency_map(saliency_map)
                main_contour = self.find_salient_regions(thresholded, min_area_ratio)
                if main_contour is not None:
                    x1, y1, x2, y2 = self.get_crop_bounds(
                        main_contour, cv_image.shape, padding_ratio, custom_size, crop_mode
                    )
                    self.visualize_process(cv_image, saliency_map, thresholded, 
                                         main_contour, (x1, y1, x2, y2))
            
            return cropped_image, output_path
            
        except Exception as e:
            print(f"Error during cropping: {str(e)}")
            return None
    
    def crop_image_from_array(self, image_array: np.ndarray, method='spectral', 
                            padding_ratio=0.1, min_area_ratio=0.01,
                            crop_mode='auto', custom_size=None) -> Optional[np.ndarray]:
        """
        Crop image from numpy array - optimized for treemap integration
        
        Args:
            image_array: Input image as RGB numpy array
            method: Saliency detection method ('spectral' or 'fine_grained')
            padding_ratio: Padding around detected salient region
            min_area_ratio: Minimum area ratio for valid salient regions
            crop_mode: Cropping mode ('auto', 'fixed_size', 'aspect_ratio', 'square')
            custom_size: Custom size constraints
            
        Returns:
            Cropped image as RGB numpy array, or None if no salient region found
        """
        try:
            # Load image from array
            cv_image, pil_image = self.load_image_from_array(image_array)
            
            # Perform saliency cropping
            cropped_array = self._perform_saliency_crop(
                cv_image, pil_image, method, padding_ratio, 
                min_area_ratio, crop_mode, custom_size
            )
            
            return cropped_array
            
        except Exception as e:
            print(f"Error during array-based cropping: {str(e)}")
            # Return original image if cropping fails
            return image_array
    
    def crop_image_from_url(self, url: str, method='spectral', 
                          padding_ratio=0.1, min_area_ratio=0.01,
                          crop_mode='auto', custom_size=None, 
                          timeout=30) -> Optional[np.ndarray]:
        """
        Download and crop image from URL - perfect for treemap integration
        
        Args:
            url: Image URL to download and crop
            method: Saliency detection method
            padding_ratio: Padding around detected salient region
            min_area_ratio: Minimum area ratio for valid salient regions
            crop_mode: Cropping mode
            custom_size: Custom size constraints
            timeout: Download timeout in seconds
            
        Returns:
            Cropped image as RGB numpy array, or None if failed
        """
        try:
            # Download image
            cv_image, pil_image = self.download_and_load_image(url, timeout)
            if cv_image is None or pil_image is None:
                return None
            
            # Perform saliency cropping
            cropped_array = self._perform_saliency_crop(
                cv_image, pil_image, method, padding_ratio, 
                min_area_ratio, crop_mode, custom_size
            )
            
            if cropped_array is None:
                # Return original if cropping failed
                return np.array(pil_image)
            
            return cropped_array
            
        except Exception as e:
            print(f"Error during URL-based cropping from {url}: {str(e)}")
            return None
    
    def _perform_saliency_crop(self, cv_image, pil_image, method='spectral', 
                             padding_ratio=0.1, min_area_ratio=0.01,
                             crop_mode='auto', custom_size=None) -> Optional[np.ndarray]:
        """
        Internal method to perform the actual saliency-based cropping
        
        Returns:
            Cropped image as RGB numpy array, or None if no salient region found
        """
        # Compute saliency map
        saliency_map = self.compute_saliency(cv_image, method)
        
        # Process saliency map
        thresholded = self.process_saliency_map(saliency_map)
        
        # Find salient regions
        main_contour = self.find_salient_regions(thresholded, min_area_ratio)
        
        if main_contour is None:
            return None
        
        # Get crop bounds
        x1, y1, x2, y2 = self.get_crop_bounds(
            main_contour, cv_image.shape, padding_ratio, custom_size, crop_mode
        )
        
        # Crop the image
        cropped_image = pil_image.crop((x1, y1, x2, y2))
        
        # Convert to numpy array (RGB)
        cropped_array = np.array(cropped_image)
        
        return cropped_array
    
    def visualize_process(self, original, saliency, thresholded, contour, crop_bounds):
        """Visualize the saliency detection process"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original image
        axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Saliency map
        axes[0, 1].imshow(saliency, cmap='hot')
        axes[0, 1].set_title('Saliency Map')
        axes[0, 1].axis('off')
        
        # Thresholded saliency
        axes[0, 2].imshow(thresholded, cmap='gray')
        axes[0, 2].set_title('Thresholded Saliency')
        axes[0, 2].axis('off')
        
        # Contour on original
        contour_img = original.copy()
        cv2.drawContours(contour_img, [contour], -1, (0, 255, 0), 3)
        axes[1, 0].imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title('Detected Salient Region')
        axes[1, 0].axis('off')
        
        # Crop bounds on original
        bounds_img = original.copy()
        x1, y1, x2, y2 = crop_bounds
        cv2.rectangle(bounds_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
        axes[1, 1].imshow(cv2.cvtColor(bounds_img, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title('Crop Bounds')
        axes[1, 1].axis('off')
        
        # Final cropped result
        cropped = original[y1:y2, x1:x2]
        axes[1, 2].imshow(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title('Cropped Result')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.show()


# Usage examples
def main():
    """Example usage showing different crop modes"""
    
    cropper = SaliencyCropper()
    
    # CHANGE THIS TO YOUR IMAGE PATH
    image_path = "images/edgar-nKC772R_qog-unsplash.jpg"

    if not os.path.exists(image_path):
        print(f"⚠️ Please place an image at '{image_path}' or modify the path")
        return
    
    print("🎯 === AUTOMATIC SIZING (Original behavior) ===")
    result = cropper.crop_image_from_path(
        image_path=image_path,
        output_path="auto_cropped.jpg",
        crop_mode='auto',
        show_process=True
    )
    
    if result:
        print("✅ Auto crop completed!")
    
    # Test URL-based cropping (for treemap integration)
    print("\n🌐 === URL-BASED CROPPING TEST ===")
    test_url = "https://i.ibb.co.com/LdmZFm7p/IMG-20240403-WA0021-jpg.jpg"
    cropped_array = cropper.crop_image_from_url(
        url=test_url,
        method='spectral',
        padding_ratio=0.1,
        crop_mode='auto'
    )
    
    if cropped_array is not None:
        print(f"✅ URL crop completed! Result shape: {cropped_array.shape}")
        # Save result for verification
        result_img = Image.fromarray(cropped_array)
        result_img.save("url_cropped_test.jpg", quality=95)
        print("Test result saved as 'url_cropped_test.jpg'")
    else:
        print("❌ URL crop failed")


if __name__ == "__main__":
    main()