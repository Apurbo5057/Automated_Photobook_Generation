import io
import cv2
import numpy as np
import requests
from typing import List, Tuple, Dict, Optional
import imagehash
from PIL import Image
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import hashlib
import warnings

# Suppress sklearn warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class ImageFilterService:
    """
    A service class for filtering images based on blur detection and similarity analysis.
    Works with image URLs instead of local files, making it suitable for web services.
    """
    
    def __init__(self, blur_threshold: float = 100.0, similarity_threshold: float = 0.95, 
                 request_timeout: int = 60):
        """
        Initialize the Image Filter Service.
        
        Args:
            blur_threshold: Threshold for blur detection (lower = more sensitive to blur)
            similarity_threshold: Threshold for similarity detection (0-1, higher = more strict)
            request_timeout: Timeout for image downloads in seconds
        """
        self.blur_threshold = blur_threshold
        self.similarity_threshold = similarity_threshold
        self.request_timeout = request_timeout
        
    def download_image(self, url: str) -> Optional[np.ndarray]:
        """
        Download image from URL and return as numpy array.
        
        Args:
            url: Image URL to download
            
        Returns:
            Image as numpy array (BGR format) or None if failed
        """
        try:
            response = requests.get(url, timeout=self.request_timeout, stream=True)
            response.raise_for_status()
            
            # Convert response content to numpy array
            image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            
            return image
            
        except Exception as e:
            print(f"Failed to download image from {url}: {str(e)}")
            return None
    
    def download_image_pil(self, url: str) -> Optional[Image.Image]:
        """
        Download image from URL and return as PIL Image.
        
        Args:
            url: Image URL to download
            
        Returns:
            PIL Image object or None if failed
        """
        try:
            response = requests.get(url, timeout=self.request_timeout, stream=True)
            response.raise_for_status()
            
            image = Image.open(io.BytesIO(response.content))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            return image
            
        except Exception as e:
            print(f"Failed to download PIL image from {url}: {str(e)}")
            return None
    
    def calculate_blur_score(self, image: np.ndarray) -> float:
        """
        Calculate blur score using Laplacian variance method.
        Higher score indicates less blur (sharper image).
        
        Args:
            image: Image as numpy array (BGR format)
            
        Returns:
            Blur score (float) - higher values mean sharper images
        """
        try:
            if image is None or image.size == 0:
                return 0.0
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Calculate Laplacian variance
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = laplacian.var()
            
            return float(variance)
            
        except Exception as e:
            print(f"Error calculating blur score: {e}")
            return 0.0
    
    def get_image_hash(self, pil_image: Image.Image) -> str:
        """
        Generate perceptual hash for similarity detection using PIL Image.
        
        Args:
            pil_image: PIL Image object
            
        Returns:
            Hash string for similarity comparison
        """
        try:
            # Use average hash for good balance of speed and accuracy
            hash_val = imagehash.average_hash(pil_image, hash_size=16)
            return str(hash_val)
            
        except Exception as e:
            print(f"Error generating image hash: {e}")
            return ""
    
    def get_image_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract color histogram features for similarity comparison.
        
        Args:
            image: Image as numpy array (BGR format)
            
        Returns:
            Feature vector as numpy array
        """
        try:
            if image is None or image.size == 0:
                return np.array([])
            
            # Resize to standard size for consistent comparison
            resized = cv2.resize(image, (64, 64))
            
            # Calculate color histograms for each channel
            hist_b = cv2.calcHist([resized], [0], None, [32], [0, 256])
            hist_g = cv2.calcHist([resized], [1], None, [32], [0, 256])
            hist_r = cv2.calcHist([resized], [2], None, [32], [0, 256])
            
            # Concatenate and normalize features
            features = np.concatenate([hist_b.flatten(), hist_g.flatten(), hist_r.flatten()])
            
            # Normalize to prevent division by zero
            feature_sum = features.sum()
            if feature_sum > 0:
                features = features / feature_sum
            
            return features
            
        except Exception as e:
            print(f"Error extracting image features: {e}")
            return np.array([])
    
    def analyze_image_quality(self, url: str) -> Dict:
        """
        Analyze a single image for blur and extract features for similarity comparison.
        
        Args:
            url: Image URL to analyze
            
        Returns:
            Dictionary containing analysis results
        """
        # Download image in both formats
        cv_image = self.download_image(url)
        pil_image = self.download_image_pil(url)
        
        result = {
            'url': url,
            'is_valid': False,
            'blur_score': 0.0,
            'is_blurry': True,
            'hash': '',
            'features': np.array([]),
            'error': None
        }
        
        try:
            if cv_image is None or pil_image is None:
                result['error'] = 'Failed to download image'
                return result
            
            # Calculate blur score
            blur_score = self.calculate_blur_score(cv_image)
            result['blur_score'] = blur_score
            result['is_blurry'] = blur_score < self.blur_threshold
            
            # Generate hash for similarity detection
            image_hash = self.get_image_hash(pil_image)
            result['hash'] = image_hash
            
            # Extract features for advanced similarity detection
            features = self.get_image_features(cv_image)
            result['features'] = features
            
            result['is_valid'] = True
            
        except Exception as e:
            result['error'] = str(e)
            print(f"Error analyzing image {url}: {e}")
        
        return result
    
    def find_blurry_images(self, image_urls: List[str]) -> List[str]:
        """
        Identify blurry images from a list of URLs.
        
        Args:
            image_urls: List of image URLs to analyze
            
        Returns:
            List of URLs that are considered blurry
        """
        print(f"Analyzing {len(image_urls)} images for blur detection...")
        
        blurry_urls = []
        
        for i, url in enumerate(image_urls, 1):
            print(f"Processing {i}/{len(image_urls)}: {url}")
            
            analysis = self.analyze_image_quality(url)
            
            if analysis['is_valid'] and analysis['is_blurry']:
                blurry_urls.append(url)
                print(f"  → Blurry (score: {analysis['blur_score']:.2f})")
            elif not analysis['is_valid']:
                print(f"  → Skipped (error: {analysis['error']})")
            else:
                print(f"  → Sharp (score: {analysis['blur_score']:.2f})")
        
        print(f"Found {len(blurry_urls)} blurry images out of {len(image_urls)} total")
        return blurry_urls
    
    def find_similar_images(self, image_urls: List[str]) -> List[List[str]]:
        """
        Find groups of similar images using perceptual hashing and feature clustering.
        
        Args:
            image_urls: List of image URLs to analyze
            
        Returns:
            List of lists, where each inner list contains URLs of similar images
        """
        print(f"Analyzing {len(image_urls)} images for similarity...")
        
        # Analyze all images
        valid_analyses = []
        
        for i, url in enumerate(image_urls, 1):
            print(f"Processing {i}/{len(image_urls)}: {url}")
            
            analysis = self.analyze_image_quality(url)
            
            if analysis['is_valid'] and len(analysis['features']) > 0:
                valid_analyses.append(analysis)
            else:
                print(f"  → Skipped for similarity analysis")
        
        if len(valid_analyses) < 2:
            print("Not enough valid images for similarity analysis")
            return []
        
        similar_groups = []
        
        # Step 1: Group by exact hash matches (exact duplicates)
        hash_groups = {}
        for analysis in valid_analyses:
            hash_val = analysis['hash']
            if hash_val:
                if hash_val not in hash_groups:
                    hash_groups[hash_val] = []
                hash_groups[hash_val].append(analysis['url'])
        
        # Add exact duplicate groups
        for group in hash_groups.values():
            if len(group) > 1:
                similar_groups.append(group)
                print(f"Exact duplicates found: {group}")
        
        # Step 2: Advanced similarity detection using features
        try:
            print("Performing advanced similarity analysis...")
            
            # Create feature matrix
            features_matrix = np.array([analysis['features'] for analysis in valid_analyses])
            
            if features_matrix.size > 0 and features_matrix.shape[1] > 0:
                # Calculate cosine similarity
                similarity_matrix = cosine_similarity(features_matrix)
                
                # Convert similarity to distance matrix
                distance_matrix = 1 - similarity_matrix
                distance_matrix = np.clip(distance_matrix, 0, 2)
                
                # Set diagonal to zero (distance from image to itself)
                np.fill_diagonal(distance_matrix, 0)
                
                # Apply DBSCAN clustering
                eps = min(1 - self.similarity_threshold, 0.5)  # Convert similarity to distance
                clustering = DBSCAN(eps=eps, metric='precomputed', min_samples=2)
                cluster_labels = clustering.fit_predict(distance_matrix)
                
                # Group images by cluster
                clusters = {}
                for i, label in enumerate(cluster_labels):
                    if label != -1:  # -1 means noise (no cluster)
                        if label not in clusters:
                            clusters[label] = []
                        clusters[label].append(valid_analyses[i]['url'])
                
                # Add clustered groups (avoid duplicates from hash matching)
                for group in clusters.values():
                    if len(group) > 1:
                        # Check if this group overlaps with existing groups
                        is_duplicate = any(
                            set(group).intersection(set(existing_group)) 
                            for existing_group in similar_groups
                        )
                        if not is_duplicate:
                            similar_groups.append(group)
                            print(f"Similar group found: {group}")
                            
        except Exception as e:
            print(f"Warning: Error in advanced similarity detection: {e}")
            print("Continuing with hash-based detection only...")
        
        print(f"Found {len(similar_groups)} groups of similar images")
        return similar_groups
    
    def filter_images(self, image_urls: List[str], keep_best_quality: bool = True) -> Dict:
        """
        Filter images by removing blurry and duplicate/similar images.
        
        Args:
            image_urls: List of image URLs to filter
            keep_best_quality: If True, keeps the sharpest image from similar groups
            
        Returns:
            Dictionary containing filtering results
        """
        print(f"Starting image filtering process for {len(image_urls)} images...")
        
        if not image_urls:
            return {
                'original_count': 0,
                'filtered_urls': [],
                'removed_blurry': [],
                'removed_similar': [],
                'statistics': {
                    'kept': 0,
                    'removed_blur': 0,
                    'removed_similarity': 0,
                    'total_removed': 0
                }
            }
        
        # Step 1: Find blurry images
        print("\n=== BLUR DETECTION ===")
        blurry_urls = set(self.find_blurry_images(image_urls))
        
        # Step 2: Find similar images
        print("\n=== SIMILARITY DETECTION ===")
        similar_groups = self.find_similar_images(image_urls)
        
        # Step 3: Determine which images to remove from similar groups
        urls_to_remove_similarity = set()
        
        for group in similar_groups:
            if keep_best_quality:
                # Analyze each image in the group to find the sharpest
                best_url = None
                best_score = -1
                
                for url in group:
                    if url not in blurry_urls:  # Don't consider already blurry images
                        analysis = self.analyze_image_quality(url)
                        if analysis['is_valid'] and analysis['blur_score'] > best_score:
                            best_score = analysis['blur_score']
                            best_url = url
                
                # If no sharp image found, keep the first one
                if best_url is None and group:
                    best_url = group[0]
                
                # Remove all others
                for url in group:
                    if url != best_url:
                        urls_to_remove_similarity.add(url)
            else:
                # Keep first image, remove the rest
                for url in group[1:]:
                    urls_to_remove_similarity.add(url)
        
        # Step 4: Create final filtered list
        all_removed = blurry_urls.union(urls_to_remove_similarity)
        filtered_urls = [url for url in image_urls if url not in all_removed]
        
        # Step 5: Prepare results
        results = {
            'original_count': len(image_urls),
            'filtered_urls': filtered_urls,
            'removed_blurry': list(blurry_urls),
            'removed_similar': list(urls_to_remove_similarity),
            'statistics': {
                'kept': len(filtered_urls),
                'removed_blur': len(blurry_urls),
                'removed_similarity': len(urls_to_remove_similarity),
                'total_removed': len(all_removed)
            }
        }
        
        # Print summary
        print("\n=== FILTERING SUMMARY ===")
        print(f"Original images: {results['original_count']}")
        print(f"Removed (blurry): {results['statistics']['removed_blur']}")
        print(f"Removed (similar): {results['statistics']['removed_similarity']}")
        print(f"Total removed: {results['statistics']['total_removed']}")
        print(f"Images kept: {results['statistics']['kept']}")
        print(f"Reduction: {((results['statistics']['total_removed'] / results['original_count']) * 100):.1f}%")
        
        return results
    
    def quick_filter(self, image_urls: List[str]) -> List[str]:
        """
        Quick filtering method that returns only the filtered URLs.
        
        Args:
            image_urls: List of image URLs to filter
            
        Returns:
            List of filtered image URLs
        """
        results = self.filter_images(image_urls, keep_best_quality=True)
        return results['filtered_urls']


# Example usage and testing
def test_image_filter():
    """Test the image filter service with sample images"""
    
    # Sample image URLs (replace with actual URLs)
    test_urls = [
        "https://i.ibb.co.com/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg",
        "https://i.ibb.co.com/xSfnm3pD/edgar-n-KC772-R-qog-unsplash.jpg",
        "https://i.ibb.co.com/Mkts0K1s/fernando-alvarez-rodriguez-M7-Gdd-Pq-Jowg-unsplash.jpg",
        "https://i.ibb.co.com/wFzHfbg9/francesca-saraco-d-S27-XGg-Ry-Q-unsplash.jpg",
        "https://i.ibb.co.com/sJdcz9z7/hans-jurgen-mager-Fbdr6g-XJBVY-unsplash.jpg",
        "https://i.ibb.co.com/6RSTcZ0s/jack-anstey-XVoy-X7l9oc-Y-unsplash.jpg",
        "https://i.ibb.co.com/2YPpnQjg/jonathan-gallegos-v-A2q0-Nro-U-unsplash.jpg",
    ]
    
    # Create filter service
    filter_service = ImageFilterService(
        blur_threshold=100.0,        # Adjust based on your needs
        similarity_threshold=0.95,   # High threshold for strict similarity
        request_timeout=60
    )
    
    try:
        print("=== TESTING IMAGE FILTER SERVICE ===")
        
        # Test filtering
        results = filter_service.filter_images(test_urls, keep_best_quality=True)
        
        print(f"\n=== RESULTS ===")
        print(f"Filtered URLs: {results['filtered_urls']}")
        print(f"Statistics: {results['statistics']}")
        
        # Test quick filter method
        # print(f"\n=== QUICK FILTER TEST ===")
        # quick_filtered = filter_service.quick_filter(test_urls)
        # print(f"Quick filtered URLs: {quick_filtered}")
        
        print("✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")


if __name__ == "__main__":
    test_image_filter()