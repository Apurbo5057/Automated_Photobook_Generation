import io
import requests
import numpy as np
from PIL import Image
from typing import List, Dict, Optional, Tuple
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from collections import defaultdict
import warnings
import cv2

# Import torch and sentence_transformers with error handling
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: torch not available, some features may be limited")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence_transformers not available, using fallback clustering")

# Suppress sklearn warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class ImageClusteringService:
    """
    A service class for clustering images based on semantic content using Sentence Transformers.
    Much more memory-efficient than CLIP for deployment scenarios.
    """
    
    def __init__(self, request_timeout: int = 30, device: Optional[str] = None, 
                 model_name: str = "clip-ViT-B-32"):
        """
        Initialize the Image Clustering Service.
        
        Args:
            request_timeout: Timeout for image downloads in seconds
            device: Device for model ("cuda", "cpu", or None for auto-detect)
            model_name: Sentence transformer model name
        """
        self.request_timeout = request_timeout
        
        # Initialize device
        if TORCH_AVAILABLE:
            self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = "cpu"
        print(f"Using device: {self.device}")
        
        # Initialize Sentence Transformer model (much more memory efficient)
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            print(f"Loading Sentence Transformer model: {model_name}")
            try:
                self.model = SentenceTransformer(model_name, device=self.device)
                print("Model loaded successfully!")
            except Exception as e:
                print(f"Failed to load {model_name}, falling back to basic visual features: {e}")
                self.model = None
        else:
            print("Sentence transformers not available, using basic visual features")
            self.model = None
            
    def download_image(self, url: str) -> Optional[Image.Image]:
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
            print(f"Failed to download image from {url}: {str(e)}")
            return None
    
    def extract_visual_features(self, pil_image: Image.Image) -> Optional[np.ndarray]:
        """
        Extract basic visual features as fallback when model fails.
        
        Args:
            pil_image: PIL Image object
            
        Returns:
            Feature vector as numpy array or None if failed
        """
        try:
            # Convert to OpenCV format
            img_array = np.array(pil_image)
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Resize to standard size
            img_resized = cv2.resize(img_bgr, (64, 64))
            
            # Extract color histograms
            hist_b = cv2.calcHist([img_resized], [0], None, [32], [0, 256])
            hist_g = cv2.calcHist([img_resized], [1], None, [32], [0, 256])
            hist_r = cv2.calcHist([img_resized], [2], None, [32], [0, 256])
            
            # Extract texture features using Laplacian
            gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            texture_features = [
                laplacian.var(),  # Texture variance
                gray.mean(),      # Brightness
                gray.std()        # Contrast
            ]
            
            # Combine features
            features = np.concatenate([
                hist_b.flatten(),
                hist_g.flatten(), 
                hist_r.flatten(),
                texture_features
            ])
            
            # Normalize
            if features.sum() > 0:
                features = features / np.linalg.norm(features)
            
            return features
            
        except Exception as e:
            print(f"Error extracting visual features: {e}")
            return None
    
    def generate_image_embedding(self, url: str) -> Optional[np.ndarray]:
        """
        Generate embedding for a single image URL.
        
        Args:
            url: Image URL to process
            
        Returns:
            Image embedding as numpy array or None if failed
        """
        try:
            # Download image
            pil_image = self.download_image(url)
            if pil_image is None:
                return None
            
            if self.model is not None:
                # Use Sentence Transformer for image encoding
                try:
                    embedding = self.model.encode(pil_image, convert_to_numpy=True)
                    return embedding.flatten()
                except Exception as e:
                    print(f"Model encoding failed for {url}: {e}")
                    # Fall back to visual features
                    return self.extract_visual_features(pil_image)
            else:
                # Use basic visual features
                return self.extract_visual_features(pil_image)
                
        except Exception as e:
            print(f"Error generating embedding for {url}: {e}")
            return None
    
    def generate_batch_embeddings_from_images(self, image_urls: List[str], images: List[Image.Image]) -> Tuple[List[str], np.ndarray]:
        """
        Generate embeddings from pre-downloaded PIL images.
        
        Args:
            image_urls: List of image URLs (for reference)
            images: List of pre-downloaded PIL Image objects
            
        Returns:
            Tuple of (valid_urls, embeddings_matrix)
        """
        valid_urls = []
        embeddings = []
        
        if len(image_urls) != len(images):
            print(f"Warning: URL count ({len(image_urls)}) doesn't match image count ({len(images)})")
            return [], np.array([])
        
        # Batch processing for sentence transformers
        if self.model is not None:
            try:
                # Filter out None images
                valid_data = [(url, img) for url, img in zip(image_urls, images) if img is not None]
                if not valid_data:
                    print("No valid images provided!")
                    return [], np.array([])
                
                valid_urls_temp, valid_images = zip(*valid_data)
                valid_urls = list(valid_urls_temp)
                
                print(f"Batch encoding {len(valid_images)} pre-downloaded images...")
                batch_embeddings = self.model.encode(list(valid_images), convert_to_numpy=True, batch_size=8)
                
                for embedding in batch_embeddings:
                    embeddings.append(embedding.flatten())
                    
                print(f"Batch encoding successful!")
                
            except Exception as e:
                print(f"Batch processing failed: {e}")
                print("Falling back to individual processing...")
                # Fall back to individual processing
                valid_urls = []
                embeddings = []
        
        # Individual processing (fallback or if no model)
        if not embeddings:
            for i, (url, pil_image) in enumerate(zip(image_urls, images), 1):
                if pil_image is None:
                    print(f"Skipping {i}/{len(image_urls)}: {url} (image is None)")
                    continue
                    
                print(f"Processing {i}/{len(image_urls)}: {url}")
                
                embedding = self.generate_embedding_from_image(pil_image)
                
                if embedding is not None:
                    valid_urls.append(url)
                    embeddings.append(embedding)
                    print(f"  → Embedding generated successfully")
                else:
                    print(f"  → Failed to generate embedding")
        
        if not embeddings:
            print("No valid embeddings generated!")
            return [], np.array([])
        
        embeddings_matrix = np.vstack(embeddings)
        print(f"Generated embeddings matrix shape: {embeddings_matrix.shape}")
        
        return valid_urls, embeddings_matrix

    def generate_embedding_from_image(self, pil_image: Image.Image) -> Optional[np.ndarray]:
        """
        Generate embedding from a PIL Image object.
        
        Args:
            pil_image: PIL Image object
            
        Returns:
            Feature embedding as numpy array or None if failed
        """
        try:
            if self.model is not None:
                # Use sentence transformer model for embedding
                embedding = self.model.encode([pil_image], convert_to_numpy=True)
                return embedding[0].flatten()
            else:
                # Use basic visual features as fallback
                return self.extract_visual_features(pil_image)
                
        except Exception as e:
            print(f"Error generating embedding from PIL image: {str(e)}")
            return None

    def cluster_images_from_cache(self, image_urls: List[str], images: List[Image.Image],
                                 max_clusters: int = 10,
                                 min_cluster_size: int = 2,
                                 prefer_method: str = "silhouette") -> Dict[str, List[str]]:
        """
        Cluster images using pre-downloaded images to avoid re-downloading.
        
        Args:
            image_urls: List of image URLs (for reference)
            images: List of pre-downloaded PIL Image objects
            max_clusters: Maximum number of clusters to create
            min_cluster_size: Minimum images per cluster
            prefer_method: Preferred clustering method ("silhouette", "elbow", "dbscan")
            
        Returns:
            Dictionary with cluster names as keys and lists of image URLs as values
        """
        print(f"Starting image clustering for {len(image_urls)} pre-downloaded images...")
        
        if not image_urls or not images:
            return {}
        
        if len(image_urls) == 1:
            return {"cluster_0": image_urls}
        
        # Step 1: Generate embeddings from pre-downloaded images
        valid_urls, embeddings = self.generate_batch_embeddings_from_images(image_urls, images)
        
        if len(valid_urls) == 0:
            print("No valid images found for clustering")
            return {}
        
        if len(valid_urls) == 1:
            return {"cluster_0": valid_urls}
        
        # Step 2: Determine optimal number of clusters
        optimal_k, method_used = self.determine_optimal_clusters(embeddings, prefer_method)
        
        # Cap the number of clusters
        optimal_k = min(optimal_k, max_clusters, len(valid_urls))
        
        print(f"\n=== CLUSTERING DECISION ===")
        print(f"Method used: {method_used}")
        print(f"Number of clusters: {optimal_k}")
        print("=" * 30)
        
        # Step 3: Perform final clustering (reuse existing logic)
        try:
            if prefer_method == "dbscan" and method_used == "dbscan":
                # Use DBSCAN if it was the chosen method
                _, dbscan_labels = self.cluster_with_dbscan(embeddings)
                if dbscan_labels is not None:
                    labels = dbscan_labels
                else:
                    # Fallback to KMeans
                    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
                    labels = kmeans.fit_predict(embeddings)
            else:
                # Use KMeans
                kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
            
            # Group URLs by cluster
            clusters = defaultdict(list)
            for url, label in zip(valid_urls, labels):
                if label != -1:  # Ignore noise points from DBSCAN
                    clusters[f"cluster_{label}"].append(url)
            
            # Remove empty clusters and very small clusters if min_cluster_size > 1
            if min_cluster_size > 1:
                clusters = {name: urls for name, urls in clusters.items() 
                           if len(urls) >= min_cluster_size}
            
            # If no clusters meet the minimum size, create one cluster with all images
            if not clusters:
                clusters = {"cluster_0": valid_urls}
            
            # Log cluster information
            print(f"\n=== CLUSTERING COMPLETE ===")
            print(f"Total clusters created: {len(clusters)}")
            for cluster_name, urls in clusters.items():
                print(f"{cluster_name}: {len(urls)} images")
            
            return dict(clusters)
            
        except Exception as e:
            print(f"Clustering failed: {str(e)}")
            # Return all images in a single cluster as fallback
            return {"cluster_0": valid_urls}

    def generate_batch_embeddings(self, image_urls: List[str]) -> Tuple[List[str], np.ndarray]:
        """
        Generate embeddings for a batch of image URLs.
        
        Args:
            image_urls: List of image URLs to process
            
        Returns:
            Tuple of (valid_urls, embeddings_matrix)
        """
        print(f"Generating embeddings for {len(image_urls)} images...")
        
        valid_urls = []
        embeddings = []
        
        # Try batch processing if model supports it
        if self.model is not None:
            try:
                # Download all images first
                images = []
                temp_valid_urls = []
                
                for i, url in enumerate(image_urls, 1):
                    print(f"Downloading {i}/{len(image_urls)}: {url}")
                    pil_image = self.download_image(url)
                    if pil_image is not None:
                        images.append(pil_image)
                        temp_valid_urls.append(url)
                
                if images:
                    print(f"Batch encoding {len(images)} images...")
                    batch_embeddings = self.model.encode(images, convert_to_numpy=True, batch_size=8)
                    
                    for i, embedding in enumerate(batch_embeddings):
                        valid_urls.append(temp_valid_urls[i])
                        embeddings.append(embedding.flatten())
                        
                    print(f"Batch encoding successful!")
                
            except Exception as e:
                print(f"Batch processing failed: {e}")
                print("Falling back to individual processing...")
                # Fall back to individual processing
                valid_urls = []
                embeddings = []
        
        # Individual processing (fallback or if no model)
        if not embeddings:
            for i, url in enumerate(image_urls, 1):
                print(f"Processing {i}/{len(image_urls)}: {url}")
                
                embedding = self.generate_image_embedding(url)
                
                if embedding is not None:
                    valid_urls.append(url)
                    embeddings.append(embedding)
                    print(f"  → Embedding generated successfully")
                else:
                    print(f"  → Failed to generate embedding")
        
        if not embeddings:
            print("No valid embeddings generated!")
            return [], np.array([])
        
        embeddings_matrix = np.vstack(embeddings)
        print(f"Generated embeddings matrix shape: {embeddings_matrix.shape}")
        
        return valid_urls, embeddings_matrix
    
    def find_optimal_clusters_elbow(self, embeddings: np.ndarray, max_k: int = 15) -> int:
        """
        Find optimal number of clusters using elbow method.
        
        Args:
            embeddings: Matrix of image embeddings
            max_k: Maximum number of clusters to test
            
        Returns:
            Optimal number of clusters
        """
        n_samples = len(embeddings)
        max_k = min(max_k, n_samples - 1, 15)  # Reasonable upper limit
        
        if max_k < 2:
            return min(2, n_samples)
        
        print("Finding optimal clusters using Elbow Method...")
        
        inertias = []
        k_range = range(2, max_k + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(embeddings)
            inertias.append(kmeans.inertia_)
            print(f"  k={k}, inertia={kmeans.inertia_:.2f}")
        
        # Calculate elbow point (point of maximum curvature)
        if len(inertias) >= 2:
            diffs = np.diff(inertias)
            if len(diffs) >= 2:
                diffs2 = np.diff(diffs)
                elbow_point = np.argmax(diffs2) + 2  # +2 because we start from k=2
            else:
                elbow_point = 2
        else:
            elbow_point = 2
        
        print(f"Elbow method suggests: {elbow_point} clusters")
        return elbow_point
    
    def find_optimal_clusters_silhouette(self, embeddings: np.ndarray, max_k: int = 15) -> int:
        """
        Find optimal number of clusters using silhouette score.
        
        Args:
            embeddings: Matrix of image embeddings
            max_k: Maximum number of clusters to test
            
        Returns:
            Optimal number of clusters
        """
        n_samples = len(embeddings)
        max_k = min(max_k, n_samples - 1, 15)  # Reasonable upper limit
        
        if max_k < 2:
            return min(2, n_samples)
        
        print("Finding optimal clusters using Silhouette Analysis...")
        
        silhouette_scores = []
        k_range = range(2, max_k + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            
            try:
                score = silhouette_score(embeddings, labels)
                silhouette_scores.append(score)
                print(f"  k={k}, silhouette_score={score:.3f}")
            except Exception as e:
                print(f"  k={k}, silhouette calculation failed: {e}")
                silhouette_scores.append(0.0)
        
        if silhouette_scores:
            optimal_k = k_range[np.argmax(silhouette_scores)]
            best_score = max(silhouette_scores)
            print(f"Silhouette method suggests: {optimal_k} clusters (score: {best_score:.3f})")
            return optimal_k
        else:
            return 2
    
    def cluster_with_dbscan(self, embeddings: np.ndarray) -> Tuple[Optional[int], Optional[np.ndarray]]:
        """
        Perform DBSCAN clustering to automatically determine clusters.
        
        Args:
            embeddings: Matrix of image embeddings
            
        Returns:
            Tuple of (number_of_clusters, cluster_labels) or (None, None) if failed
        """
        print("Finding clusters using DBSCAN...")
        
        # Try different eps values to find optimal clustering
        eps_values = np.linspace(0.1, 1.0, 10)
        best_eps = None
        best_score = -1
        best_labels = None
        best_n_clusters = 0
        
        for eps in eps_values:
            try:
                dbscan = DBSCAN(eps=eps, min_samples=2, metric='cosine')
                labels = dbscan.fit_predict(embeddings)
                
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)
                noise_ratio = n_noise / len(labels)
                
                # Only consider if we have reasonable clustering
                if n_clusters > 1 and noise_ratio < 0.5:
                    try:
                        score = silhouette_score(embeddings, labels)
                        print(f"  eps={eps:.2f}, clusters={n_clusters}, noise={noise_ratio:.1%}, score={score:.3f}")
                        
                        if score > best_score:
                            best_score = score
                            best_eps = eps
                            best_labels = labels
                            best_n_clusters = n_clusters
                    except:
                        continue
                        
            except Exception as e:
                continue
        
        if best_eps is not None:
            print(f"DBSCAN suggests: {best_n_clusters} clusters (eps={best_eps:.3f}, score={best_score:.3f})")
            return best_n_clusters, best_labels
        else:
            print("DBSCAN could not find suitable clustering")
            return None, None
    
    def determine_optimal_clusters(self, embeddings: np.ndarray, 
                                 prefer_method: str = "silhouette") -> Tuple[int, str]:
        """
        Determine optimal number of clusters using multiple methods.
        
        Args:
            embeddings: Matrix of image embeddings
            prefer_method: Preferred method ("silhouette", "elbow", or "dbscan")
            
        Returns:
            Tuple of (optimal_k, method_used)
        """
        n_samples = len(embeddings)
        
        # Handle edge cases
        if n_samples < 2:
            return 1, "default"
        elif n_samples == 2:
            return 2, "default"
        
        methods_results = {}
        
        try:
            # Method 1: Silhouette Score (usually most reliable)
            sil_k = self.find_optimal_clusters_silhouette(embeddings)
            methods_results['silhouette'] = sil_k
        except Exception as e:
            print(f"Silhouette method failed: {e}")
        
        try:
            # Method 2: Elbow Method
            elbow_k = self.find_optimal_clusters_elbow(embeddings)
            methods_results['elbow'] = elbow_k
        except Exception as e:
            print(f"Elbow method failed: {e}")
        
        try:
            # Method 3: DBSCAN (automatic cluster detection)
            dbscan_k, _ = self.cluster_with_dbscan(embeddings)
            if dbscan_k:
                methods_results['dbscan'] = dbscan_k
        except Exception as e:
            print(f"DBSCAN method failed: {e}")
        
        # Choose optimal k based on preferred method or consensus
        if prefer_method in methods_results:
            optimal_k = methods_results[prefer_method]
            method_used = prefer_method
        elif methods_results:
            # Use silhouette if available, otherwise use consensus
            if 'silhouette' in methods_results:
                optimal_k = methods_results['silhouette']
                method_used = 'silhouette'
            else:
                # Use most frequent suggestion
                k_values = list(methods_results.values())
                optimal_k = max(set(k_values), key=k_values.count)
                method_used = 'consensus'
        else:
            # Fallback: reasonable default based on number of images
            optimal_k = min(max(2, n_samples // 3), 8)  # 2-8 clusters
            method_used = 'fallback'
        
        print(f"\nSelected {optimal_k} clusters using {method_used} method")
        return optimal_k, method_used
    
    def cluster_images(self, image_urls: List[str], 
                      max_clusters: int = 10,
                      min_cluster_size: int = 2,
                      prefer_method: str = "silhouette") -> Dict[str, List[str]]:
        """
        Cluster images based on semantic content using embeddings.
        
        Args:
            image_urls: List of image URLs to cluster
            max_clusters: Maximum number of clusters to create
            min_cluster_size: Minimum images per cluster
            prefer_method: Preferred clustering method ("silhouette", "elbow", "dbscan")
            
        Returns:
            Dictionary with cluster names as keys and lists of image URLs as values
        """
        print(f"Starting image clustering for {len(image_urls)} images...")
        
        if not image_urls:
            return {}
        
        if len(image_urls) == 1:
            return {"cluster_0": image_urls}
        
        # Step 1: Generate embeddings for all images
        valid_urls, embeddings = self.generate_batch_embeddings(image_urls)
        
        if len(valid_urls) == 0:
            print("No valid images found for clustering")
            return {}
        
        if len(valid_urls) == 1:
            return {"cluster_0": valid_urls}
        
        # Step 2: Determine optimal number of clusters
        optimal_k, method_used = self.determine_optimal_clusters(embeddings, prefer_method)
        
        # Cap the number of clusters
        optimal_k = min(optimal_k, max_clusters, len(valid_urls))
        
        print(f"\n=== CLUSTERING DECISION ===")
        print(f"Method used: {method_used}")
        print(f"Number of clusters: {optimal_k}")
        print("=" * 30)
        
        # Step 3: Perform final clustering
        try:
            if prefer_method == "dbscan" and method_used == "dbscan":
                # Use DBSCAN if it was the chosen method
                _, dbscan_labels = self.cluster_with_dbscan(embeddings)
                if dbscan_labels is not None:
                    labels = dbscan_labels
                else:
                    # Fallback to KMeans
                    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
                    labels = kmeans.fit_predict(embeddings)
            else:
                # Use KMeans
                kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                
        except Exception as e:
            print(f"Clustering failed: {e}")
            # Emergency fallback: put all images in one cluster
            labels = [0] * len(valid_urls)
        
        # Step 4: Group images by cluster
        clusters = defaultdict(list)
        noise_images = []
        
        for i, label in enumerate(labels):
            if label == -1:  # DBSCAN noise points
                noise_images.append(valid_urls[i])
            else:
                clusters[label].append(valid_urls[i])
        
        # Step 5: Handle small clusters and noise
        final_clusters = {}
        cluster_index = 0
        
        for label, urls in clusters.items():
            if len(urls) >= min_cluster_size:
                final_clusters[f"cluster_{cluster_index}"] = urls
                cluster_index += 1
                print(f"Cluster {cluster_index-1}: {len(urls)} images")
            else:
                # Merge small clusters with noise
                noise_images.extend(urls)
        
        # Handle noise images
        if noise_images:
            if len(noise_images) >= min_cluster_size:
                final_clusters[f"cluster_{cluster_index}"] = noise_images
                print(f"Cluster {cluster_index} (misc): {len(noise_images)} images")
            elif final_clusters:
                # Distribute noise images to existing clusters
                for i, url in enumerate(noise_images):
                    cluster_key = f"cluster_{i % len(final_clusters)}"
                    final_clusters[cluster_key].append(url)
                print(f"Distributed {len(noise_images)} misc images to existing clusters")
            else:
                # Create a single cluster with all noise images
                final_clusters["cluster_0"] = noise_images
                print(f"Created single cluster with {len(noise_images)} images")
        
        # Step 6: Handle case where no valid clusters were formed
        if not final_clusters and valid_urls:
            final_clusters["cluster_0"] = valid_urls
            print(f"Fallback: Created single cluster with all {len(valid_urls)} images")
        
        print(f"\n=== CLUSTERING COMPLETE ===")
        print(f"Total clusters created: {len(final_clusters)}")
        for cluster_name, urls in final_clusters.items():
            print(f"{cluster_name}: {len(urls)} images")
        
        return final_clusters
    
    def cluster_images_simple(self, image_urls: List[str], target_clusters: int = 3) -> Dict[str, List[str]]:
        """
        Simple clustering method with a fixed number of clusters.
        Useful when you want a specific number of clusters.
        
        Args:
            image_urls: List of image URLs to cluster
            target_clusters: Desired number of clusters
            
        Returns:
            Dictionary with cluster names as keys and lists of image URLs as values
        """
        print(f"Clustering {len(image_urls)} images into {target_clusters} clusters...")
        
        if not image_urls:
            return {}
        
        if len(image_urls) <= target_clusters:
            # If we have fewer images than desired clusters, put each in its own cluster
            result = {}
            for i, url in enumerate(image_urls):
                result[f"cluster_{i}"] = [url]
            return result
        
        # Generate embeddings
        valid_urls, embeddings = self.generate_batch_embeddings(image_urls)
        
        if len(valid_urls) <= target_clusters:
            result = {}
            for i, url in enumerate(valid_urls):
                result[f"cluster_{i}"] = [url]
            return result
        
        # Perform KMeans clustering
        try:
            kmeans = KMeans(n_clusters=target_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            
            # Group by clusters
            clusters = defaultdict(list)
            for i, label in enumerate(labels):
                clusters[label].append(valid_urls[i])
            
            # Convert to final format
            final_clusters = {}
            for i, (label, urls) in enumerate(clusters.items()):
                final_clusters[f"cluster_{i}"] = urls
                print(f"Cluster {i}: {len(urls)} images")
            
            return final_clusters
            
        except Exception as e:
            print(f"Clustering failed: {e}")
            # Fallback: distribute images evenly
            result = {}
            for i in range(target_clusters):
                result[f"cluster_{i}"] = []
            
            for i, url in enumerate(valid_urls):
                cluster_idx = i % target_clusters
                result[f"cluster_{cluster_idx}"].append(url)
            
            return result


# Example usage and testing
def test_image_clustering():
    """Test the image clustering service with sample images"""
    
    # Sample image URLs (replace with actual URLs)
    test_urls = [
        "https://i.ibb.co/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg",
        "https://i.ibb.co/xSfnm3pD/edgar-n-KC772-R-qog-unsplash.jpg",
        "https://i.ibb.co/Mkts0K1s/fernando-alvarez-rodriguez-M7-Gdd-Pq-Jowg-unsplash.jpg",
        "https://i.ibb.co/wFzHfbg9/francesca-saraco-d-S27-XGg-Ry-Q-unsplash.jpg",
        "https://i.ibb.co/sJdcz9z7/hans-jurgen-mager-Fbdr6g-XJBVY-unsplash.jpg",
        "https://i.ibb.co/6RSTcZ0s/jack-anstey-XVoy-X7l9oc-Y-unsplash.jpg",
        "https://i.ibb.co/2YPpnQjg/jonathan-gallegos-v-A2q0-Nro-U-unsplash.jpg",
        "https://i.ibb.co/YFX706Tq/paul-green-5l-Rx-NLHf-ZOY-unsplash.jpg"
    ]
    
    # Create clustering service with Sentence Transformers
    clustering_service = ImageClusteringService(
        request_timeout=30,
        model_name="clip-ViT-B-32"  # Much more memory efficient than PyTorch CLIP
    )
    
    try:
        print("=== TESTING IMAGE CLUSTERING SERVICE ===")
        
        # Test automatic clustering
        clusters = clustering_service.cluster_images(
            image_urls=test_urls,
            max_clusters=5,
            min_cluster_size=2,
            prefer_method="silhouette"
        )
        
        print(f"\n=== CLUSTERING RESULTS ===")
        for cluster_name, urls in clusters.items():
            print(f"{cluster_name}: {len(urls)} images")
            for url in urls:
                print(f"  - {url}")
        
        # Test simple clustering with fixed number
        # print(f"\n=== TESTING SIMPLE CLUSTERING ===")
        # simple_clusters = clustering_service.cluster_images_simple(test_urls, target_clusters=3)
        
        # print(f"Simple clustering results:")
        # for cluster_name, urls in simple_clusters.items():
        #     print(f"{cluster_name}: {len(urls)} images")
        
        print("✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")


if __name__ == "__main__":
    test_image_clustering()