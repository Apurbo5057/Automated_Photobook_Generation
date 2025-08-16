import os
import torch
import clip
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.cluster import DBSCAN
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import shutil

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Load and embed images
image_folder = "images"
image_paths = [os.path.join(image_folder, fname) for fname in os.listdir(image_folder)]
embeddings = []

print(f"Processing {len(image_paths)} images...")
for i, path in enumerate(image_paths):
    if i % 10 == 0:
        print(f"Processed {i}/{len(image_paths)} images")
    
    image = preprocess(Image.open(path)).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model.encode_image(image)
        embeddings.append(embedding.cpu().numpy().flatten())

embeddings = np.vstack(embeddings)
print(f"Generated embeddings shape: {embeddings.shape}")

# Method 1: Elbow Method
def find_optimal_clusters_elbow(embeddings, max_k=20):
    """Find optimal number of clusters using elbow method"""
    max_k = min(max_k, len(embeddings) - 1)
    inertias = []
    K_range = range(2, max_k + 1)
    
    print("Running Elbow Method...")
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(embeddings)
        inertias.append(kmeans.inertia_)
    
    # Calculate elbow point (simplified)
    # Find the point with maximum curvature
    diffs = np.diff(inertias)
    diffs2 = np.diff(diffs)
    elbow_point = np.argmax(diffs2) + 2  # +2 because we start from k=2
    
    return elbow_point, K_range, inertias

# Method 2: Silhouette Score
def find_optimal_clusters_silhouette(embeddings, max_k=20):
    """Find optimal number of clusters using silhouette score"""
    max_k = min(max_k, len(embeddings) - 1)
    silhouette_scores = []
    K_range = range(2, max_k + 1)
    
    print("Running Silhouette Analysis...")
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels)
        silhouette_scores.append(score)
        print(f"k={k}, silhouette_score={score:.3f}")
    
    optimal_k = K_range[np.argmax(silhouette_scores)]
    return optimal_k, K_range, silhouette_scores

# Method 3: DBSCAN (density-based clustering)
def find_optimal_clusters_dbscan(embeddings):
    """Use DBSCAN to automatically determine clusters"""
    print("Running DBSCAN...")
    
    # Try different eps values to find a good one
    eps_values = np.linspace(0.1, 2.0, 20)
    best_eps = None
    best_score = -1
    best_n_clusters = 0
    
    for eps in eps_values:
        dbscan = DBSCAN(eps=eps, min_samples=2)
        labels = dbscan.fit_predict(embeddings)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        if n_clusters > 1 and n_noise < len(embeddings) * 0.5:  # Less than 50% noise
            try:
                score = silhouette_score(embeddings, labels)
                if score > best_score:
                    best_score = score
                    best_eps = eps
                    best_n_clusters = n_clusters
            except:
                continue
    
    if best_eps is not None:
        dbscan = DBSCAN(eps=best_eps, min_samples=2)
        labels = dbscan.fit_predict(embeddings)
        return best_n_clusters, labels, best_eps
    else:
        return None, None, None

# Method 4: Gap Statistic (simplified version)
def find_optimal_clusters_gap(embeddings, max_k=20):
    """Find optimal clusters using gap statistic"""
    max_k = min(max_k, len(embeddings) - 1)
    gaps = []
    K_range = range(2, max_k + 1)
    
    print("Running Gap Statistic...")
    for k in K_range:
        # Fit KMeans
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(embeddings)
        
        # Calculate within-cluster sum of squares
        wk = kmeans.inertia_
        
        # Generate random reference data
        random_data = np.random.uniform(
            embeddings.min(axis=0), 
            embeddings.max(axis=0), 
            embeddings.shape
        )
        
        # Fit KMeans to random data
        kmeans_random = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_random.fit(random_data)
        wk_random = kmeans_random.inertia_
        
        # Calculate gap
        gap = np.log(wk_random) - np.log(wk)
        gaps.append(gap)
    
    # Find first local maximum
    optimal_k = K_range[np.argmax(gaps)]
    return optimal_k, K_range, gaps

# Main execution
print("\n" + "="*50)
print("FINDING OPTIMAL NUMBER OF CLUSTERS")
print("="*50)

# Try different methods
methods_results = {}

try:
    # Method 1: Elbow Method
    elbow_k, K_range, inertias = find_optimal_clusters_elbow(embeddings)
    methods_results['Elbow'] = elbow_k
    print(f"\nElbow Method suggests: {elbow_k} clusters")
except Exception as e:
    print(f"Elbow method failed: {e}")

try:
    # Method 2: Silhouette Score
    sil_k, K_range, sil_scores = find_optimal_clusters_silhouette(embeddings)
    methods_results['Silhouette'] = sil_k
    print(f"Silhouette Method suggests: {sil_k} clusters")
except Exception as e:
    print(f"Silhouette method failed: {e}")

try:
    # Method 3: DBSCAN
    dbscan_k, dbscan_labels, dbscan_eps = find_optimal_clusters_dbscan(embeddings)
    if dbscan_k:
        methods_results['DBSCAN'] = dbscan_k
        print(f"DBSCAN suggests: {dbscan_k} clusters (eps={dbscan_eps:.3f})")
except Exception as e:
    print(f"DBSCAN method failed: {e}")

try:
    # Method 4: Gap Statistic
    gap_k, K_range, gaps = find_optimal_clusters_gap(embeddings)
    methods_results['Gap'] = gap_k
    print(f"Gap Statistic suggests: {gap_k} clusters")
except Exception as e:
    print(f"Gap statistic method failed: {e}")

# Determine final number of clusters
if methods_results:
    # Use the most common suggestion, or silhouette score if available
    if 'Silhouette' in methods_results:
        optimal_k = methods_results['Silhouette']
        method_used = 'Silhouette'
    else:
        # Use most frequent suggestion
        k_values = list(methods_results.values())
        optimal_k = max(set(k_values), key=k_values.count)
        method_used = 'Consensus'
    
    print(f"\n" + "="*50)
    print(f"FINAL DECISION: {optimal_k} clusters (using {method_used} method)")
    print("="*50)
    
    # Perform final clustering
    if 'DBSCAN' in methods_results and method_used == 'DBSCAN':
        # Use DBSCAN results
        final_labels = dbscan_labels
        print(f"Using DBSCAN clustering with eps={dbscan_eps:.3f}")
    else:
        # Use KMeans with optimal k
        final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        final_labels = final_kmeans.fit_predict(embeddings)
        print(f"Using KMeans clustering with k={optimal_k}")
    
    # Create cluster folders and move images
    cluster_folders = defaultdict(list)
    for i, label in enumerate(final_labels):
        if label != -1:  # Ignore noise points in DBSCAN
            cluster_folders[label].append(image_paths[i])
    
    # Clean up previous clustering
    if os.path.exists("clustered"):
        shutil.rmtree("clustered")
    
    os.makedirs("clustered", exist_ok=True)
    
    print(f"\nCreating {len(cluster_folders)} clusters:")
    for label, files in cluster_folders.items():
        folder = f"clustered/cluster_{label}"
        os.makedirs(folder, exist_ok=True)
        print(f"Cluster {label}: {len(files)} images")
        
        for file in files:
            filename = os.path.basename(file)
            shutil.copy(file, os.path.join(folder, filename))
    
    # Handle noise points (for DBSCAN)
    noise_points = [i for i, label in enumerate(final_labels) if label == -1]
    if noise_points:
        noise_folder = "clustered/noise"
        os.makedirs(noise_folder, exist_ok=True)
        print(f"Noise: {len(noise_points)} images")
        
        for i in noise_points:
            filename = os.path.basename(image_paths[i])
            shutil.copy(image_paths[i], os.path.join(noise_folder, filename))
    
    # Save clustering summary
    with open("clustered/clustering_summary.txt", "w") as f:
        f.write(f"Clustering Summary\n")
        f.write(f"="*50 + "\n")
        f.write(f"Total images: {len(image_paths)}\n")
        f.write(f"Method used: {method_used}\n")
        f.write(f"Number of clusters: {len(cluster_folders)}\n")
        f.write(f"Optimal k suggestions:\n")
        for method, k in methods_results.items():
            f.write(f"  {method}: {k}\n")
        f.write(f"\nCluster sizes:\n")
        for label, files in cluster_folders.items():
            f.write(f"  Cluster {label}: {len(files)} images\n")
        if noise_points:
            f.write(f"  Noise: {len(noise_points)} images\n")
    
    print(f"\nClustering complete! Check the 'clustered' folder.")
    print(f"Summary saved to 'clustered/clustering_summary.txt'")

else:
    print("All clustering methods failed. Using default k=5")
    optimal_k = 5
    kmeans = KMeans(n_clusters=optimal_k, random_state=42)
    labels = kmeans.fit_predict(embeddings)
    
    # Save with default clustering
    cluster_folders = defaultdict(list)
    for i, label in enumerate(labels):
        cluster_folders[label].append(image_paths[i])
    
    os.makedirs("clustered", exist_ok=True)
    for label, files in cluster_folders.items():
        folder = f"clustered/cluster_{label}"
        os.makedirs(folder, exist_ok=True)
        for file in files:
            shutil.copy(file, folder)