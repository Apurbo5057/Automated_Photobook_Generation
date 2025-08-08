#!/usr/bin/env python3
"""
Image Filter Script - Remove Blurry and Similar Images
This script filters out blurry images and finds similar/duplicate images in a folder.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
import shutil
from typing import List, Tuple, Dict
import hashlib
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import imagehash
from PIL import Image

class ImageFilter:
    def __init__(self, folder_path: str, blur_threshold: float = 100.0, similarity_threshold: float = 0.95):
        """
        Initialize the ImageFilter
        
        Args:
            folder_path: Path to the images folder
            blur_threshold: Threshold for blur detection (lower = more blurry)
            similarity_threshold: Threshold for similarity detection (0-1, higher = more similar)
        """
        self.folder_path = Path(folder_path)
        self.blur_threshold = blur_threshold
        self.similarity_threshold = similarity_threshold
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
    def calculate_blur_score(self, image_path: str) -> float:
        """
        Calculate blur score using Laplacian variance method
        Higher score = less blurry
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return 0
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = laplacian.var()
            return variance
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return 0
    
    def get_image_hash(self, image_path: str) -> str:
        """
        Generate perceptual hash for similarity detection
        """
        try:
            with Image.open(image_path) as img:
                # Use average hash for good balance of speed and accuracy
                hash_val = imagehash.average_hash(img, hash_size=16)
                return str(hash_val)
        except Exception as e:
            print(f"Error hashing {image_path}: {e}")
            return ""
    
    def get_image_features(self, image_path: str) -> np.ndarray:
        """
        Extract basic image features for similarity comparison
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return np.array([])
            
            # Resize to standard size for comparison
            image = cv2.resize(image, (64, 64))
            
            # Calculate color histograms
            hist_b = cv2.calcHist([image], [0], None, [32], [0, 256])
            hist_g = cv2.calcHist([image], [1], None, [32], [0, 256])
            hist_r = cv2.calcHist([image], [2], None, [32], [0, 256])
            
            # Flatten and normalize
            features = np.concatenate([hist_b.flatten(), hist_g.flatten(), hist_r.flatten()])
            features = features / (features.sum() + 1e-7)  # Normalize
            
            return features
        except Exception as e:
            print(f"Error extracting features from {image_path}: {e}")
            return np.array([])
    
    def find_blurry_images(self) -> List[str]:
        """
        Find blurry images based on blur threshold
        """
        blurry_images = []
        image_files = [f for f in self.folder_path.glob('**/*') if f.suffix.lower() in self.supported_formats]
        
        print(f"Analyzing {len(image_files)} images for blur...")
        
        for img_path in image_files:
            blur_score = self.calculate_blur_score(str(img_path))
            if blur_score < self.blur_threshold:
                blurry_images.append(str(img_path))
                print(f"Blurry: {img_path.name} (score: {blur_score:.2f})")
        
        return blurry_images
    
    def find_similar_images(self) -> List[List[str]]:
        """
        Find groups of similar images using perceptual hashing and clustering
        """
        image_files = [f for f in self.folder_path.glob('**/*') if f.suffix.lower() in self.supported_formats]
        
        print(f"Analyzing {len(image_files)} images for similarity...")
        
        # Generate hashes and features
        image_data = []
        for img_path in image_files:
            hash_val = self.get_image_hash(str(img_path))
            features = self.get_image_features(str(img_path))
            
            if hash_val and len(features) > 0:
                image_data.append({
                    'path': str(img_path),
                    'hash': hash_val,
                    'features': features
                })
        
        if len(image_data) < 2:
            return []
        
        # Group by exact hash matches first
        hash_groups = {}
        for item in image_data:
            hash_val = item['hash']
            if hash_val not in hash_groups:
                hash_groups[hash_val] = []
            hash_groups[hash_val].append(item['path'])
        
        similar_groups = []
        
        # Add exact matches
        for group in hash_groups.values():
            if len(group) > 1:
                similar_groups.append(group)
        
        # Find similar images using feature comparison only if we have enough data
        if len(image_data) >= 2:
            try:
                features_matrix = np.array([item['features'] for item in image_data])
                
                # Ensure we have valid features
                if features_matrix.size > 0 and features_matrix.shape[1] > 0:
                    similarity_matrix = cosine_similarity(features_matrix)
                    
                    # Convert similarity to distance and ensure non-negative
                    distance_matrix = 1 - similarity_matrix
                    distance_matrix = np.clip(distance_matrix, 0, 2)
                    
                    # Make diagonal zero (distance from image to itself)
                    np.fill_diagonal(distance_matrix, 0)
                    
                    # Apply DBSCAN clustering with adjusted epsilon
                    eps = min(1 - self.similarity_threshold, 0.5)  # Cap epsilon to reasonable value
                    clustering = DBSCAN(eps=eps, metric='precomputed', min_samples=2)
                    cluster_labels = clustering.fit_predict(distance_matrix)
                    
                    # Group images by cluster
                    clusters = {}
                    for i, label in enumerate(cluster_labels):
                        if label != -1:  # -1 means noise (no cluster)
                            if label not in clusters:
                                clusters[label] = []
                            clusters[label].append(image_data[i]['path'])
                    
                    # Add clustered groups (avoid duplicates from hash matching)
                    for group in clusters.values():
                        if len(group) > 1:
                            # Check if this group is already in similar_groups (from hash matching)
                            is_duplicate = any(set(group) == set(existing_group) for existing_group in similar_groups)
                            if not is_duplicate:
                                similar_groups.append(group)
                                
            except Exception as e:
                print(f"Warning: Error in similarity clustering: {e}")
                print("Continuing with hash-based similarity detection only...")
        
        return similar_groups
    
    def create_filtered_folder(self, output_folder: str = None) -> None:
        """
        Create a new folder with filtered images (removing blurry and duplicate images)
        """
        if output_folder is None:
            output_folder = str(self.folder_path.parent / f"{self.folder_path.name}_filtered")
        
        output_path = Path(output_folder)
        output_path.mkdir(exist_ok=True)
        
        print("Finding blurry images...")
        blurry_images = set(self.find_blurry_images())
        
        print("Finding similar images...")
        similar_groups = self.find_similar_images()
        
        # For each group of similar images, keep only the first one (or best quality)
        images_to_remove = set()
        for group in similar_groups:
            print(f"Similar group found: {[Path(p).name for p in group]}")
            # Keep the first image, remove the rest
            for img_path in group[1:]:
                images_to_remove.add(img_path)
        
        # Get all image files
        all_images = [str(f) for f in self.folder_path.glob('**/*') if f.suffix.lower() in self.supported_formats]
        
        # Copy non-filtered images to output folder
        kept_images = 0
        removed_images = 0
        
        for img_path in all_images:
            img_path_obj = Path(img_path)
            
            if img_path in blurry_images or img_path in images_to_remove:
                removed_images += 1
                print(f"Removed: {img_path_obj.name}")
            else:
                # Copy to output folder
                relative_path = img_path_obj.relative_to(self.folder_path)
                output_file = output_path / relative_path
                output_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, output_file)
                kept_images += 1
        
        print(f"\nFiltering complete!")
        print(f"Original images: {len(all_images)}")
        print(f"Blurry images removed: {len(blurry_images)}")
        print(f"Duplicate/similar images removed: {len(images_to_remove)}")
        print(f"Images kept: {kept_images}")
        print(f"Filtered images saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Filter out blurry and similar images from a folder")
    parser.add_argument("folder_path", help="Path to the images folder")
    parser.add_argument("--blur-threshold", type=float, default=100.0,
                       help="Blur threshold (lower = more sensitive to blur)")
    parser.add_argument("--similarity-threshold", type=float, default=0.95,
                       help="Similarity threshold (0-1, higher = more strict)")
    parser.add_argument("--output", help="Output folder path (default: folder_name_filtered)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.folder_path):
        print(f"Error: Folder '{args.folder_path}' does not exist.")
        return
    
    print(f"Processing images in: {args.folder_path}")
    print(f"Blur threshold: {args.blur_threshold}")
    print(f"Similarity threshold: {args.similarity_threshold}")
    
    filter_obj = ImageFilter(args.folder_path, args.blur_threshold, args.similarity_threshold)
    filter_obj.create_filtered_folder(args.output)

if __name__ == "__main__":
    main()