import io
import torch
import clip
import requests
import numpy as np
from PIL import Image
from typing import List, Dict, Optional, Tuple
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from collections import defaultdict
import warnings

# Suppress sklearn warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class ImageClusteringService:
    """
    A service class for clustering images based on semantic content using CLIP embeddings.
    Works with image URLs and returns clustered image groups for collage generation.
    """
    
    def __init__(self, request_timeout: int = 30, device: Optional[str] = None):
        """
        Initialize the Image Clustering Service.
        
        Args:
            request_timeout: Timeout for image downloads in seconds
            device: Device for CLIP model ("cuda", "cpu", or None for auto-detect)
        """
        self.request_timeout = request_timeout
        
        # Initialize CLIP model
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading CLIP model on {self.device}...")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        print("CLIP model loaded successfully!")
        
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
    
    def generate_image_embedding(self, url: str) -> Optional[np.ndarray]:
        """
        Generate CLIP embedding for a single image URL.
        
        Args:
            url: Image URL to process
            
        Returns:
            CLIP embedding as numpy array or None if failed
        """
        try:
            # Download image
            pil_image = self.download_image(url)
            if pil_image is None:
                return None
            
            # Preprocess image for CLIP
            image_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            
            # Generate embedding
            with torch.no_grad():
                embedding = self.model.encode_image(image_tensor)
                return embedding.cpu().numpy().flatten()
                
        except Exception as e:
            print(f"Error generating embedding for {url}: {e}")
            return None
    
    def generate_batch_embeddings(self, image_urls: List[str]) -> Tuple[List[str], np.ndarray]:
        """
        Generate CLIP embeddings for a batch of image URLs.
        
        Args:
            image_urls: List of image URLs to process
            
        Returns:
            Tuple of (valid_urls, embeddings_matrix)
        """
        print(f"Generating CLIP embeddings for {len(image_urls)} images...")
        
        valid_urls = []
        embeddings = []
        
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
        Cluster images based on semantic content using CLIP embeddings.
        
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
    # Using different categories to test clustering
    test_urls = [
        "https://i.ibb.co.com/x8LTGWnY/andy-holmes-D6-Tq-Ia-t-WRY-unsplash.jpg",
        "https://i.ibb.co.com/xSfnm3pD/edgar-n-KC772-R-qog-unsplash.jpg",
        "https://i.ibb.co.com/Mkts0K1s/fernando-alvarez-rodriguez-M7-Gdd-Pq-Jowg-unsplash.jpg",
        "https://i.ibb.co.com/wFzHfbg9/francesca-saraco-d-S27-XGg-Ry-Q-unsplash.jpg",
        "https://i.ibb.co.com/sJdcz9z7/hans-jurgen-mager-Fbdr6g-XJBVY-unsplash.jpg",
        "https://i.ibb.co.com/6RSTcZ0s/jack-anstey-XVoy-X7l9oc-Y-unsplash.jpg",
        "https://i.ibb.co.com/2YPpnQjg/jonathan-gallegos-v-A2q0-Nro-U-unsplash.jpg",
        "https://i.ibb.co.com/YFX706Tq/paul-green-5l-Rx-NLHf-ZOY-unsplash.jpg"
    ]
    

    
    
    # Create clustering service
    clustering_service = ImageClusteringService(request_timeout=30)
    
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
        print(f"\n=== TESTING SIMPLE CLUSTERING ===")
        simple_clusters = clustering_service.cluster_images_simple(test_urls, target_clusters=3)
        
        print(f"Simple clustering results:")
        for cluster_name, urls in simple_clusters.items():
            print(f"{cluster_name}: {len(urls)} images")
        
        print("✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")


if __name__ == "__main__":
    test_image_clustering()