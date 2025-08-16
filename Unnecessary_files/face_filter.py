import os
import cv2
import numpy as np
from PIL import Image, ExifTags
import json
import shutil
from collections import defaultdict
import argparse

class SimpleFaceIntelligence:
    def __init__(self):
        # Load Haar cascades (lightweight, CPU-friendly)
        cascade_path = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        
        print("Face Intelligence initialized with Haar cascades")
    
    def detect_faces(self, image_path):
        """Detect faces in image and return face information"""
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                return []
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30)
            )
            
            face_data = []
            img_height, img_width = gray.shape
            
            for (x, y, w, h) in faces:
                face_roi_gray = gray[y:y+h, x:x+w]
                face_roi_color = img[y:y+h, x:x+w]
                
                # Calculate face quality metrics
                face_info = self.analyze_face_quality(
                    face_roi_gray, face_roi_color, x, y, w, h, img_width, img_height
                )
                face_data.append(face_info)
            
            return face_data
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return []
    
    def analyze_face_quality(self, face_gray, face_color, x, y, w, h, img_width, img_height):
        """Analyze face quality and return metrics"""
        face_info = {
            'bbox': (x, y, w, h),
            'face_size_score': 0,
            'eyes_open_score': 0,
            'smile_score': 0,
            'frontal_score': 0,
            'overall_score': 0
        }
        
        # 1. Face Size Score (larger faces generally better)
        face_area = w * h
        image_area = img_width * img_height
        face_ratio = face_area / image_area
        face_info['face_size_score'] = min(100, face_ratio * 1000)  # Scale to 0-100
        
        # 2. Eyes Open Score (detect eyes in face)
        eyes = self.eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=3)
        if len(eyes) >= 2:
            face_info['eyes_open_score'] = 90  # High score if both eyes detected
        elif len(eyes) == 1:
            face_info['eyes_open_score'] = 50  # Medium score if one eye detected
        else:
            face_info['eyes_open_score'] = 10   # Low score if no eyes detected
        
        # 3. Smile Score (detect smile in face)
        smiles = self.smile_cascade.detectMultiScale(
            face_gray, 
            scaleFactor=1.8, 
            minNeighbors=20,
            minSize=(25, 25)
        )
        face_info['smile_score'] = min(100, len(smiles) * 60)  # Scale based on smile detection
        
        # 4. Frontal Score (based on face aspect ratio - frontal faces tend to be more square)
        aspect_ratio = w / h
        if 0.75 <= aspect_ratio <= 1.25:  # Good frontal face ratio
            face_info['frontal_score'] = 85
        elif 0.6 <= aspect_ratio <= 1.4:   # Acceptable ratio
            face_info['frontal_score'] = 60
        else:
            face_info['frontal_score'] = 30  # Poor ratio (profile view)
        
        # 5. Image quality score (based on blur detection)
        blur_score = self.calculate_blur_score(face_gray)
        
        # Calculate overall score (weighted average)
        weights = {
            'face_size': 0.25,
            'eyes_open': 0.25,
            'smile': 0.20,
            'frontal': 0.20,
            'blur': 0.10
        }
        
        face_info['overall_score'] = (
            face_info['face_size_score'] * weights['face_size'] +
            face_info['eyes_open_score'] * weights['eyes_open'] +
            face_info['smile_score'] * weights['smile'] +
            face_info['frontal_score'] * weights['frontal'] +
            blur_score * weights['blur']
        )
        
        return face_info
    
    def calculate_blur_score(self, gray_image):
        """Calculate blur score using Laplacian variance"""
        try:
            laplacian_var = cv2.Laplacian(gray_image, cv2.CV_64F).var()
            # Scale to 0-100 (higher variance = less blur = better score)
            blur_score = min(100, laplacian_var / 10)
            return blur_score
        except:
            return 50  # Default score if calculation fails
    
    def cluster_faces(self, all_face_data, similarity_threshold=0.3):
        """Simple face clustering based on size and position similarity"""
        face_clusters = []
        processed_faces = set()
        
        for img_path, faces in all_face_data.items():
            for i, face in enumerate(faces):
                face_id = f"{img_path}_{i}"
                if face_id in processed_faces:
                    continue
                
                # Start new cluster
                cluster = [{'image': img_path, 'face_idx': i, 'face_data': face}]
                processed_faces.add(face_id)
                
                # Find similar faces
                for other_img_path, other_faces in all_face_data.items():
                    for j, other_face in enumerate(other_faces):
                        other_face_id = f"{other_img_path}_{j}"
                        if other_face_id in processed_faces:
                            continue
                        
                        # Simple similarity based on face size ratio
                        similarity = self.calculate_face_similarity(face, other_face)
                        if similarity > similarity_threshold:
                            cluster.append({
                                'image': other_img_path, 
                                'face_idx': j, 
                                'face_data': other_face
                            })
                            processed_faces.add(other_face_id)
                
                if len(cluster) > 1:  # Only keep clusters with multiple faces
                    face_clusters.append(cluster)
        
        return face_clusters
    
    def calculate_face_similarity(self, face1, face2):
        """Calculate similarity between two faces based on size ratio"""
        bbox1 = face1['bbox']
        bbox2 = face2['bbox']
        
        # Compare face sizes
        area1 = bbox1[2] * bbox1[3]  # w * h
        area2 = bbox2[2] * bbox2[3]  # w * h
        
        size_similarity = min(area1, area2) / max(area1, area2)
        
        # Compare aspect ratios
        ratio1 = bbox1[2] / bbox1[3]
        ratio2 = bbox2[2] / bbox2[3]
        ratio_similarity = min(ratio1, ratio2) / max(ratio1, ratio2)
        
        return (size_similarity + ratio_similarity) / 2

def process_images_folder(folder_path, output_folder="face_filtered", min_face_score=60):
    """Process all images in folder and filter by face quality"""
    
    face_intel = SimpleFaceIntelligence()
    all_face_data = {}
    image_scores = {}
    
    # Get all image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = []
    
    if os.path.isdir(folder_path):
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(image_extensions):
                    image_files.append(os.path.join(root, file))
    else:
        print(f"Folder not found: {folder_path}")
        return
    
    print(f"Processing {len(image_files)} images...")
    
    # Process each image
    for i, image_path in enumerate(image_files):
        if i % 10 == 0:
            print(f"Processed {i}/{len(image_files)} images")
        
        faces = face_intel.detect_faces(image_path)
        all_face_data[image_path] = faces
        
        if faces:
            # Calculate image score based on best face
            best_face_score = max(face['overall_score'] for face in faces)
            image_scores[image_path] = {
                'num_faces': len(faces),
                'best_face_score': best_face_score,
                'all_faces': faces
            }
        else:
            image_scores[image_path] = {
                'num_faces': 0,
                'best_face_score': 0,
                'all_faces': []
            }
    
    # Create output directories
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(f"{output_folder}/high_quality_faces", exist_ok=True)
    os.makedirs(f"{output_folder}/medium_quality_faces", exist_ok=True)
    os.makedirs(f"{output_folder}/low_quality_faces", exist_ok=True)
    os.makedirs(f"{output_folder}/no_faces", exist_ok=True)
    
    # Filter and organize images
    stats = {'high': 0, 'medium': 0, 'low': 0, 'no_faces': 0}
    
    for image_path, score_data in image_scores.items():
        filename = os.path.basename(image_path)
        best_score = score_data['best_face_score']
        
        if score_data['num_faces'] == 0:
            shutil.copy(image_path, f"{output_folder}/no_faces/{filename}")
            stats['no_faces'] += 1
        elif best_score >= 75:
            shutil.copy(image_path, f"{output_folder}/high_quality_faces/{filename}")
            stats['high'] += 1
        elif best_score >= 50:
            shutil.copy(image_path, f"{output_folder}/medium_quality_faces/{filename}")
            stats['medium'] += 1
        else:
            shutil.copy(image_path, f"{output_folder}/low_quality_faces/{filename}")
            stats['low'] += 1
    
    # Face clustering
    print("Clustering faces...")
    face_clusters = face_intel.cluster_faces(all_face_data)
    
    # Save face clusters information
    cluster_info = []
    for i, cluster in enumerate(face_clusters):
        cluster_data = {
            'cluster_id': i,
            'size': len(cluster),
            'faces': []
        }
        for face in cluster:
            cluster_data['faces'].append({
                'image': face['image'],
                'face_score': face['face_data']['overall_score'],
                'bbox': face['face_data']['bbox']
            })
        cluster_info.append(cluster_data)
    
    # Save results
    results = {
        'total_images': len(image_files),
        'statistics': stats,
        'face_clusters': len(face_clusters),
        'cluster_details': cluster_info,
        'top_scored_images': sorted(
            [(path, data['best_face_score']) for path, data in image_scores.items() if data['best_face_score'] > 0],
            key=lambda x: x[1],
            reverse=True
        )[:20]  # Top 20 images
    }
    
    with open(f"{output_folder}/face_analysis_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create summary report
    with open(f"{output_folder}/summary_report.txt", 'w') as f:
        f.write("FACE INTELLIGENCE ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total images processed: {len(image_files)}\n")
        f.write(f"Images with high quality faces (75+ score): {stats['high']}\n")
        f.write(f"Images with medium quality faces (50-74 score): {stats['medium']}\n")
        f.write(f"Images with low quality faces (<50 score): {stats['low']}\n")
        f.write(f"Images with no faces detected: {stats['no_faces']}\n")
        f.write(f"\nFace clusters found: {len(face_clusters)}\n")
        
        f.write(f"\nTop 10 highest scoring images:\n")
        for i, (path, score) in enumerate(results['top_scored_images'][:10], 1):
            f.write(f"{i}. {os.path.basename(path)} - Score: {score:.1f}\n")
    
    print(f"\nFace analysis complete!")
    print(f"Results saved to '{output_folder}' folder")
    print(f"High quality faces: {stats['high']} images")
    print(f"Medium quality faces: {stats['medium']} images")
    print(f"Low quality faces: {stats['low']} images")
    print(f"No faces detected: {stats['no_faces']} images")
    print(f"Face clusters found: {len(face_clusters)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Filter travel photos by face quality')
    parser.add_argument('--input', '-i', default='face_filter', help='Input folder path (default: clustered)')
    parser.add_argument('--output', '-o', default='face_filtered', help='Output folder path (default: face_filtered)')
    parser.add_argument('--min-score', type=int, default=50, help='Minimum face score threshold (default: 50)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Creating example with images folder...")
        args.input = 'face_filter'
    
    process_images_folder(args.input, args.output, args.min_score)