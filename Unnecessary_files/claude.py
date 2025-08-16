import os
import numpy as np
from skimage import io, transform
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional
from enum import Enum

@dataclass
class Rectangle:
    """Represents a rectangle with position and size"""
    x: int
    y: int
    width: int
    height: int
    image_index: int = -1
    aspect_ratio: float = 1.0
    
    @property
    def area(self) -> int:
        return self.width * self.height
    
    @property
    def right(self) -> int:
        return self.x + self.width
    
    @property
    def bottom(self) -> int:
        return self.y + self.height
    
    def contains_point(self, x: int, y: int) -> bool:
        return self.x <= x < self.right and self.y <= y < self.bottom
    
    def overlaps(self, other: 'Rectangle') -> bool:
        return not (self.right <= other.x or other.right <= self.x or 
                   self.bottom <= other.y or other.bottom <= self.y)

class PackingStrategy(Enum):
    BOTTOM_LEFT = "bottom_left"
    BEST_FIT = "best_fit"
    GENETIC = "genetic"
    GOLDEN_RATIO = "golden_ratio"
    TREEMAP = "treemap"  # New: full-coverage tiling

class DynamicLayoutGenerator:
    def __init__(self, canvas_width: int, canvas_height: int, 
                 spacing: int = 10, border_size: int = 5):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.spacing = spacing
        self.border_size = border_size
        self.rectangles: List[Rectangle] = []
        
    def get_image_aspect_ratios(self, image_dir: str) -> List[float]:
        """Get aspect ratios of all images in directory"""
        image_files = sorted([
            f for f in os.listdir(image_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        
        aspect_ratios = []
        for file in image_files:
            try:
                img = io.imread(os.path.join(image_dir, file))
                h, w = img.shape[:2]
                aspect_ratios.append(w / h)
            except:
                aspect_ratios.append(1.0)  # Default square aspect ratio
        
        return aspect_ratios
    
    def calculate_optimal_sizes(self, num_images: int, aspect_ratios: List[float], 
                              strategy: str = "balanced") -> List[Tuple[int, int]]:
        """Calculate optimal sizes for images based on canvas and aesthetic principles"""
        # More aggressive area calculation to fill more space
        total_area = self.canvas_width * self.canvas_height
        
        # Account for spacing and packing inefficiency
        # Estimate total spacing area needed
        estimated_spacing_area = num_images * self.spacing * self.spacing * 4
        usable_area = total_area * 0.75  # Use 75% of canvas for better space utilization
        
        # Less restrictive size constraints for better space filling
        min_size = 200  # Larger minimum dimension
        max_width = self.canvas_width // 2  # Max half canvas width
        max_height = self.canvas_height // 2  # Max half canvas height
        
        if strategy == "equal_area":
            # Equal area distribution
            target_area = usable_area // (num_images * 1.1)  # Reduced safety margin
            sizes = []
            for ar in aspect_ratios:
                height = int(math.sqrt(target_area / ar))
                width = int(height * ar)
                sizes.append((max(min_size, width), max(min_size, height)))
        
        elif strategy == "golden_ratio":
            # Use golden ratio principles
            golden = 1.618
            sizes = []
            # More aggressive base area for better space filling
            base_area = usable_area / (num_images * 1.5)  # Less conservative
            
            for i, ar in enumerate(aspect_ratios):
                if i == 0:  # Make first image larger (hero image)
                    area = base_area * golden
                else:
                    area = base_area
                
                height = int(math.sqrt(area / ar))
                width = int(height * ar)
                sizes.append((max(min_size, width), max(min_size, height)))
        
        elif strategy == "hierarchy":
            # Create visual hierarchy - largest to smallest
            areas = []
            total_weight = sum(range(1, num_images + 1))
            
            for i in range(num_images):
                weight = num_images - i
                area = (usable_area * weight) / (total_weight * 1.3)  # Less safety factor
                areas.append(area)
            
            sizes = []
            for area, ar in zip(areas, aspect_ratios):
                height = int(math.sqrt(area / ar))
                width = int(height * ar)
                sizes.append((max(min_size, width), max(min_size, height)))
        
        else:  # balanced
            # Balanced approach with some variation
            sizes = []
            variation_factors = [1.1, 0.9, 1.0, 0.8, 1.2] * (num_images // 5 + 1)
            base_area = usable_area / (num_images * 1.2)  # Less safety factor
            
            for i, ar in enumerate(aspect_ratios):
                factor = variation_factors[i % len(variation_factors)]
                area = base_area * factor
                height = int(math.sqrt(area / ar))
                width = int(height * ar)
                sizes.append((max(min_size, width), max(min_size, height)))
        
        # More aggressive size adjustment to ensure fitting
        adjusted_sizes = []
        for width, height in sizes:
            # Apply maximum constraints first
            if width > max_width:
                height = int(height * max_width / width)
                width = max_width
            if height > max_height:
                width = int(width * max_height / height)
                height = max_height
            
            # Ensure minimum size
            width = max(min_size, width)
            height = max(min_size, height)
            
            adjusted_sizes.append((width, height))
        
        return adjusted_sizes
    
    def bottom_left_fill_packing(self, rectangles: List[Rectangle]) -> bool:
        """Bottom-Left Fill algorithm for 2D rectangle packing"""
        # Sort rectangles by area (descending) for better packing
        sorted_rects = sorted(rectangles, key=lambda r: r.area, reverse=True)
        placed_rects = []
        
        for rect in sorted_rects:
            best_position = self.find_best_position_blf(rect, placed_rects)
            if best_position:
                rect.x, rect.y = best_position
                placed_rects.append(rect)
            else:
                return False  # Couldn't place all rectangles
        
        self.rectangles = placed_rects
        return True
    
    def find_best_position_blf(self, rect: Rectangle, 
                              placed_rects: List[Rectangle]) -> Optional[Tuple[int, int]]:
        """Find the best bottom-left position for a rectangle"""
        # Start with grid-based search for better coverage
        step_size = max(20, min(rect.width, rect.height) // 4)
        positions = []
        
        # Add systematic grid positions
        for y in range(self.spacing, self.canvas_height - rect.height - self.spacing + 1, step_size):
            for x in range(self.spacing, self.canvas_width - rect.width - self.spacing + 1, step_size):
                positions.append((x, y))
        
        # Add corner positions of existing rectangles
        for placed in placed_rects:
            potential_positions = [
                (placed.x, placed.bottom + self.spacing),
                (placed.right + self.spacing, placed.y),
                (placed.right + self.spacing, placed.bottom + self.spacing),
                (placed.x - rect.width - self.spacing, placed.y),
                (placed.x, placed.y - rect.height - self.spacing)
            ]
            positions.extend(potential_positions)
        
        # Remove duplicates and invalid positions
        valid_positions = []
        for x, y in set(positions):
            if (x >= self.spacing and 
                y >= self.spacing and 
                x + rect.width + self.spacing <= self.canvas_width and 
                y + rect.height + self.spacing <= self.canvas_height):
                valid_positions.append((x, y))
        
        # Sort by bottom-left preference (y first, then x)
        valid_positions.sort(key=lambda p: (p[1], p[0]))
        
        for x, y in valid_positions:
            test_rect = Rectangle(x, y, rect.width, rect.height)
            
            # Check for overlaps with placed rectangles (with spacing)
            overlap_found = False
            for placed in placed_rects:
                expanded_placed = Rectangle(
                    placed.x - self.spacing, 
                    placed.y - self.spacing,
                    placed.width + 2 * self.spacing, 
                    placed.height + 2 * self.spacing
                )
                if test_rect.overlaps(expanded_placed):
                    overlap_found = True
                    break
            
            if not overlap_found:
                return (x, y)
        
        return None
    
    def expand_rect(self, rect: Rectangle, margin: int) -> Rectangle:
        """Expand rectangle by margin for spacing"""
        return Rectangle(
            rect.x - margin, rect.y - margin,
            rect.width + 2 * margin, rect.height + 2 * margin
        )
    
    def best_fit_packing(self, rectangles: List[Rectangle]) -> bool:
        """Best Fit Decreasing algorithm"""
        sorted_rects = sorted(rectangles, key=lambda r: max(r.width, r.height), reverse=True)
        placed_rects = []
        
        for rect in sorted_rects:
            best_position = self.find_best_fit_position(rect, placed_rects)
            if best_position:
                rect.x, rect.y = best_position
                placed_rects.append(rect)
            else:
                return False
        
        self.rectangles = placed_rects
        return True
    
    def find_best_fit_position(self, rect: Rectangle, 
                              placed_rects: List[Rectangle]) -> Optional[Tuple[int, int]]:
        """Find position that minimizes wasted space"""
        best_position = None
        best_waste = float('inf')
        
        # Adaptive grid based on image size
        step = max(10, min(rect.width, rect.height) // 8)
        
        for y in range(self.spacing, self.canvas_height - rect.height - self.spacing + 1, step):
            for x in range(self.spacing, self.canvas_width - rect.width - self.spacing + 1, step):
                test_rect = Rectangle(x, y, rect.width, rect.height)
                
                # Check for overlaps with placed rectangles (with spacing)
                overlap_found = False
                for placed in placed_rects:
                    expanded_placed = Rectangle(
                        placed.x - self.spacing, 
                        placed.y - self.spacing,
                        placed.width + 2 * self.spacing, 
                        placed.height + 2 * self.spacing
                    )
                    if test_rect.overlaps(expanded_placed):
                        overlap_found = True
                        break
                
                if not overlap_found:
                    # Calculate waste (how much empty space around)
                    waste = self.calculate_waste(test_rect, placed_rects)
                    if waste < best_waste:
                        best_waste = waste
                        best_position = (x, y)
        
        return best_position
    
    def calculate_waste(self, rect: Rectangle, placed_rects: List[Rectangle]) -> float:
        """Calculate wasted space around a rectangle"""
        # Simple waste calculation - distance to nearest neighbors
        if not placed_rects:
            return rect.x + rect.y  # Prefer top-left
        
        min_distance = min(
            min(abs(rect.x - placed.right), abs(rect.right - placed.x),
                abs(rect.y - placed.bottom), abs(rect.bottom - placed.y))
            for placed in placed_rects
        )
        
        return min_distance
    
    def genetic_packing(self, rectangles: List[Rectangle], generations: int = 100) -> bool:
        """Genetic algorithm for optimal packing"""
        population_size = 20
        mutation_rate = 0.1
        
        # Initialize population with random permutations
        population = []
        for _ in range(population_size):
            individual = rectangles.copy()
            random.shuffle(individual)
            population.append(individual)
        
        for generation in range(generations):
            # Evaluate fitness
            fitness_scores = []
            for individual in population:
                fitness = self.evaluate_packing_fitness(individual)
                fitness_scores.append(fitness)
            
            # Selection and crossover
            new_population = []
            for _ in range(population_size):
                parent1 = self.tournament_selection(population, fitness_scores)
                parent2 = self.tournament_selection(population, fitness_scores)
                child = self.crossover(parent1, parent2)
                
                if random.random() < mutation_rate:
                    child = self.mutate(child)
                
                new_population.append(child)
            
            population = new_population
        
        # Select best individual
        best_fitness = -1
        best_individual = None
        
        for individual in population:
            temp_rects = individual.copy()
            if self.bottom_left_fill_packing(temp_rects):
                fitness = self.evaluate_packing_fitness(temp_rects)
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_individual = temp_rects
        
        if best_individual:
            self.rectangles = best_individual
            return True
        
        return False
    
    def evaluate_packing_fitness(self, rectangles: List[Rectangle]) -> float:
        """Evaluate fitness of a packing solution"""
        temp_generator = DynamicLayoutGenerator(
            self.canvas_width, self.canvas_height, self.spacing, self.border_size
        )
        
        if not temp_generator.bottom_left_fill_packing(rectangles.copy()):
            return 0.0  # Invalid packing
        
        # Fitness based on area utilization and aesthetic balance
        total_area = sum(r.area for r in temp_generator.rectangles)
        utilization = total_area / (self.canvas_width * self.canvas_height)
        
        # Balance score (prefer rectangles spread across canvas)
        balance_score = self.calculate_balance_score(temp_generator.rectangles)
        
        return utilization * 0.7 + balance_score * 0.3
    
    def calculate_balance_score(self, rectangles: List[Rectangle]) -> float:
        """Calculate how well-balanced the layout is"""
        if not rectangles:
            return 0.0
        
        # Calculate center of mass
        total_area = sum(r.area for r in rectangles)
        com_x = sum((r.x + r.width/2) * r.area for r in rectangles) / total_area
        com_y = sum((r.y + r.height/2) * r.area for r in rectangles) / total_area
        
        # Compare to canvas center
        canvas_center_x = self.canvas_width / 2
        canvas_center_y = self.canvas_height / 2
        
        distance = math.sqrt((com_x - canvas_center_x)**2 + (com_y - canvas_center_y)**2)
        max_distance = math.sqrt(canvas_center_x**2 + canvas_center_y**2)
        
        return 1.0 - (distance / max_distance)
    
    def tournament_selection(self, population, fitness_scores, tournament_size=3):
        """Tournament selection for genetic algorithm"""
        tournament_indices = random.sample(range(len(population)), tournament_size)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_index = tournament_indices[tournament_fitness.index(max(tournament_fitness))]
        return population[winner_index].copy()
    
    def crossover(self, parent1, parent2):
        """Order crossover for rectangle sequences"""
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        
        child = [None] * size
        child[start:end] = parent1[start:end]
        
        pointer = end
        for rect in parent2[end:] + parent2[:end]:
            if rect not in child:
                child[pointer % size] = rect
                pointer += 1
        
        return child
    
    def mutate(self, individual):
        """Swap mutation"""
        if len(individual) > 1:
            i, j = random.sample(range(len(individual)), 2)
            individual[i], individual[j] = individual[j], individual[i]
        return individual
    
    def _to_rgb(self, img, bg_color=(255, 255, 255)):
        """Ensure image is RGB. If RGBA, composite onto bg_color."""
        if len(img.shape) == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3:4] / 255.0
            rgb_img = np.full((*img.shape[:2], 3), bg_color, dtype=np.uint8)
            for j in range(3):
                rgb_img[:, :, j] = (img[:, :, j] * alpha[:, :, 0] + bg_color[j] * (1 - alpha[:, :, 0])).astype(np.uint8)
            return rgb_img
        if len(img.shape) == 2:
            return np.repeat(img[:, :, None], 3, axis=2).astype(np.uint8)
        return img[:, :, :3]
    
    def _saliency_center(self, img_rgb: np.ndarray) -> Tuple[float, float]:
        """Approximate saliency center using gradient magnitude centroid."""
        gray = (0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]).astype(np.float32)
        # Gradient magnitude
        gy, gx = np.gradient(gray)
        mag = np.sqrt(gx * gx + gy * gy) + 1e-6
        total = float(mag.sum())
        h, w = gray.shape
        if total <= 0:
            return w / 2.0, h / 2.0
        xs = np.arange(w, dtype=np.float32)
        ys = np.arange(h, dtype=np.float32)
        cx = float((mag.sum(axis=0) * xs).sum() / total)
        cy = float((mag.sum(axis=1) * ys).sum() / total)
        return cx, cy
    
    def _resize_cover(self, img_rgb: np.ndarray, dst_w: int, dst_h: int, crop_focus: str = "saliency", saliency_blend: float = 0.5, edge_avoid: float = 0.12) -> np.ndarray:
        """Resize with cover fit and crop. If saliency center sits near edges (risk of over-crop),
        blend with image center. saliency_blend in [0..1] controls how much to trust saliency.
        edge_avoid is a fraction of min(dim) considered too close to edge."""
        if dst_w <= 0 or dst_h <= 0:
            return np.zeros((max(1, dst_h), max(1, dst_w), 3), dtype=np.uint8)
        h, w = img_rgb.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
        # Compute scale to fully cover target
        scale = max(dst_w / w, dst_h / h)
        new_w = max(1, int(math.ceil(w * scale)))
        new_h = max(1, int(math.ceil(h * scale)))
        pil = Image.fromarray(img_rgb)
        pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        # Determine crop center
        cx = new_w / 2.0
        cy = new_h / 2.0
        if crop_focus == "saliency":
            sx, sy = self._saliency_center(np.array(pil))
            # If saliency is too close to an edge, blend back toward center to avoid over-cropping
            min_dim = float(min(new_w, new_h))
            too_edge = (min(sx, new_w - sx, sy, new_h - sy) < edge_avoid * min_dim)
            blend = saliency_blend * (0.5 if too_edge else 1.0)
            cx = (1 - blend) * cx + blend * sx
            cy = (1 - blend) * cy + blend * sy
        # Clamp crop window
        left = int(max(0, min(cx - dst_w / 2.0, new_w - dst_w)))
        top = int(max(0, min(cy - dst_h / 2.0, new_h - dst_h)))
        pil = pil.crop((left, top, left + dst_w, top + dst_h))
        return np.array(pil, dtype=np.uint8)
    
    def _treemap_split(self, weights: List[float], x: int, y: int, w: int, h: int, horizontal_first: Optional[bool] = None) -> List[Tuple[int, int, int, int]]:
        """Simple recursive slice-and-dice treemap that fills the region exactly."""
        if not weights:
            return []
        if len(weights) == 1:
            return [(int(x), int(y), int(w), int(h))]
        total = float(sum(weights))
        if total <= 0:
            # fall back to equal split
            weights = [1.0 for _ in weights]
            total = float(len(weights))
        # Decide split orientation by current aspect if not provided
        if horizontal_first is None:
            horizontal_first = (w >= h)
        # Partition weights into two groups with sums as equal as possible
        half = total / 2.0
        acc = 0.0
        idx = 0
        for i, wt in enumerate(weights):
            if acc + wt > half and i > 0:
                idx = i
                break
            acc += wt
            idx = i + 1
        left_weights = weights[:idx]
        right_weights = weights[idx:]
        sum_left = sum(left_weights)
        sum_right = sum(right_weights)
        if horizontal_first:
            # vertical split (left/right)
            gap = self.spacing
            split_w = 0 if total == 0 else int(round((w - gap) * (sum_left / total)))
            left_rects = self._treemap_split(left_weights, x, y, split_w, h, not horizontal_first)
            right_rects = self._treemap_split(right_weights, x + split_w + gap, y, w - split_w - gap, h, not horizontal_first)
            return left_rects + right_rects
        else:
            # horizontal split (top/bottom)
            gap = self.spacing
            split_h = 0 if total == 0 else int(round((h - gap) * (sum_left / total)))
            top_rects = self._treemap_split(left_weights, x, y, w, split_h, not horizontal_first)
            bottom_rects = self._treemap_split(right_weights, x, y + split_h + gap, w, h - split_h - gap, not horizontal_first)
            return top_rects + bottom_rects

    def treemap_packing(self, num_images: int, size_strategy: str = "hierarchy", last_tile_boost: float = 1.25) -> bool:
        """Generate rectangles that tile the canvas using a treemap. Applies a small boost to the smallest tile
        to avoid overly thin slices and improve visibility."""
        if num_images <= 0:
            self.rectangles = []
            return True
        # weights: hierarchy -> decreasing weights, balanced/equal -> equal
        if size_strategy == "hierarchy":
            weights = list(range(num_images, 0, -1))
        else:
            weights = [1] * num_images
        # Smooth very small tiles (bottom quartile) and boost the smallest
        avg_w = sum(weights) / len(weights)
        small_idx = sorted(range(len(weights)), key=lambda i: weights[i])[:max(1, len(weights)//4)]
        for i in small_idx:
            weights[i] = max(weights[i], 0.6 * avg_w)
        # Boost the smallest a bit to increase width
        smallest = min(range(len(weights)), key=lambda i: weights[i])
        weights[smallest] *= last_tile_boost
        # Build rects
        x0 = self.spacing
        y0 = self.spacing
        w0 = self.canvas_width - 2 * self.spacing
        h0 = self.canvas_height - 2 * self.spacing
        rects = self._treemap_split(weights, x0, y0, w0, h0)
        self.rectangles = [Rectangle(x, y, max(1, w), max(1, h), i, 1.0) for i, (x, y, w, h) in enumerate(rects)]
        return True

    def create_dynamic_collage(self, image_dir: str, output_path: str,
                             strategy: PackingStrategy = PackingStrategy.BEST_FIT,
                             size_strategy: str = "balanced",
                             bg_color: Tuple[int, int, int] = (255, 255, 255),
                             border_color: Tuple[int, int, int] = (255, 255, 255),
                             crop_focus: str = "saliency",
                             saliency_blend: float = 0.6,
                             edge_avoid: float = 0.12,
                             fill_full_page: bool = True,
                             treemap_boost: float = 1.25):
        """Create a dynamic collage with optimal packing and cover-fit crops.
        saliency_blend blends saliency with center to avoid harsh crops; edge_avoid reduces edge-hugging crops.
        treemap_boost increases the smallest tile width slightly in treemap mode."""
        
        # Get image files and aspect ratios
        image_files = sorted([
            f for f in os.listdir(image_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        
        if not image_files:
            raise ValueError("No images found in directory")
        
        num_images = len(image_files)
        aspect_ratios = self.get_image_aspect_ratios(image_dir)
        
        print(f"Packing {num_images} images using {strategy.value} strategy...")
        
        # Calculate optimal sizes
        sizes = self.calculate_optimal_sizes(num_images, aspect_ratios, size_strategy)
        
        # Debug information
        print(f"Canvas size: {self.canvas_width}x{self.canvas_height}")
        print(f"Calculated image sizes: {sizes}")
        total_image_area = sum(w * h for w, h in sizes)
        canvas_area = self.canvas_width * self.canvas_height
        print(f"Total image area: {total_image_area:,} / Canvas area: {canvas_area:,} ({100*total_image_area/canvas_area:.1f}%)")
        
        # Create rectangles
        rectangles = []
        for i, ((width, height), ar) in enumerate(zip(sizes, aspect_ratios)):
            rect = Rectangle(0, 0, width, height, i, ar)
            rectangles.append(rect)
        
        # Apply packing strategy
        success = False
        if strategy == PackingStrategy.BOTTOM_LEFT:
            success = self.bottom_left_fill_packing(rectangles)
        elif strategy == PackingStrategy.BEST_FIT:
            success = self.best_fit_packing(rectangles)
        elif strategy == PackingStrategy.GENETIC:
            success = self.genetic_packing(rectangles, generations=50)
        elif strategy == PackingStrategy.GOLDEN_RATIO:
            # Use golden ratio sizing with best fit packing
            sizes = self.calculate_optimal_sizes(num_images, aspect_ratios, "golden_ratio")
            rectangles = [Rectangle(0, 0, w, h, i, ar) for i, ((w, h), ar) in enumerate(zip(sizes, aspect_ratios))]
            success = self.best_fit_packing(rectangles)
        elif strategy == PackingStrategy.TREEMAP:
            success = self.treemap_packing(len(image_files), size_strategy, last_tile_boost=treemap_boost)
        
        if not success:
            print("Warning: Could not pack all images optimally, trying simpler approach...")
            # Try with smaller sizes as fallback
            smaller_sizes = [(w//2, h//2) for w, h in sizes]
            rectangles = [Rectangle(0, 0, w, h, i, ar) for i, ((w, h), ar) in enumerate(zip(smaller_sizes, aspect_ratios))]
            success = self.bottom_left_fill_packing(rectangles)
        
        if not success:
            # Last resort: create a simple grid layout
            print("Falling back to simple grid layout...")
            success = self.create_simple_grid_fallback(len(image_files), aspect_ratios)
        
        if not success:
            raise RuntimeError("Failed to pack images in canvas")
        
        # Center and optionally scale up
        self.center_layout()
        self.scale_to_fill_space()
        
        # If we still have low utilization and want full-page coverage, switch to treemap tiling
        total_image_area = sum(r.area for r in self.rectangles)
        utilization_ratio = total_image_area / (self.canvas_width * self.canvas_height)
        if fill_full_page and utilization_ratio < 0.85 and strategy != PackingStrategy.TREEMAP:
            print(f"Utilization {utilization_ratio:.2f} too low -> switching to TREEMAP tiling")
            self.treemap_packing(len(image_files), size_strategy, last_tile_boost=treemap_boost)
        
        # Create the collage
        collage = np.full((self.canvas_height, self.canvas_width, 3), bg_color, dtype=np.uint8)
        
        for rect in self.rectangles:
            if rect.image_index < len(image_files):
                # Load and convert to RGB
                img = io.imread(os.path.join(image_dir, image_files[rect.image_index]))
                img_rgb = self._to_rgb(img, bg_color)
                
                # Fit with cover + crop (saliency or center)
                target_w = max(1, rect.width - 2 * self.border_size)
                target_h = max(1, rect.height - 2 * self.border_size)
                fitted = self._resize_cover(img_rgb, target_w, target_h, crop_focus=crop_focus, saliency_blend=saliency_blend, edge_avoid=edge_avoid)
                
                # Add border and paste
                img_with_border = self.add_border(fitted, border_color, self.border_size)
                h, w = img_with_border.shape[:2]
                end_y = min(rect.y + h, self.canvas_height)
                end_x = min(rect.x + w, self.canvas_width)
                collage[rect.y:end_y, rect.x:end_x] = img_with_border[:end_y-rect.y, :end_x-rect.x, :3]
        
        # Save result
        io.imsave(output_path, collage)
        
        # Display statistics
        total_image_area = sum(r.area for r in self.rectangles)
        utilization = (total_image_area / (self.canvas_width * self.canvas_height)) * 100
        print(f"Layout complete! Area utilization: {utilization:.1f}%")
        
        # Show result
        plt.figure(figsize=(12, 8))
        plt.imshow(collage)
        plt.title(f"Dynamic Layout - {strategy.value.replace('_', ' ').title()} Strategy")
        plt.axis('off')
        plt.show()
        
        return collage
    
    def add_border(self, img, color, thickness=5):
        """Add border to an image"""
        h, w = img.shape[:2]
        new_w = w + 2 * thickness
        new_h = h + 2 * thickness
        
        img_mode = "RGBA" if img.shape[-1] == 4 else "RGB"
        border_img = Image.new(img_mode, (new_w, new_h), color if img_mode == "RGB" else (*color, 255))
        
        img_pil = Image.fromarray(img, img_mode)
        border_img.paste(img_pil, (thickness, thickness))
        
        return np.array(border_img)
    
    def create_simple_grid_fallback(self, num_images: int, aspect_ratios: List[float]) -> bool:
        """Simple grid fallback when packing fails"""
        # Calculate grid dimensions
        cols = int(math.ceil(math.sqrt(num_images)))
        rows = int(math.ceil(num_images / cols))
        
        # Calculate cell dimensions
        available_width = self.canvas_width - (cols + 1) * self.spacing
        available_height = self.canvas_height - (rows + 1) * self.spacing
        
        cell_width = available_width // cols
        cell_height = available_height // rows
        
        self.rectangles = []
        
        for i in range(num_images):
            row = i // cols
            col = i % cols
            
            x = self.spacing + col * (cell_width + self.spacing)
            y = self.spacing + row * (cell_height + self.spacing)
            
            # Adjust size to maintain aspect ratio
            ar = aspect_ratios[i] if i < len(aspect_ratios) else 1.0
            
            if cell_width / cell_height > ar:
                # Width is limiting factor
                width = min(cell_width, int(cell_height * ar))
                height = int(width / ar)
            else:
                # Height is limiting factor  
                height = min(cell_height, int(cell_width / ar))
                width = int(height * ar)
            
            # Center in cell
            x += (cell_width - width) // 2
            y += (cell_height - height) // 2
            
            rect = Rectangle(x, y, width, height, i, ar)
            self.rectangles.append(rect)
        
        return True
    
    def center_layout(self):
        """Translate all placed rectangles so their bounding box is centered on the canvas.
        Keeps a spacing margin from edges when possible."""
        if not self.rectangles:
            return
        
        min_x = min(r.x for r in self.rectangles)
        min_y = min(r.y for r in self.rectangles)
        max_right = max(r.right for r in self.rectangles)
        max_bottom = max(r.bottom for r in self.rectangles)
        
        layout_w = max_right - min_x
        layout_h = max_bottom - min_y
        
        # Target top-left so that the layout is visually centered
        target_x = (self.canvas_width - layout_w) // 2
        target_y = (self.canvas_height - layout_h) // 2
        
        # Respect a minimal spacing margin where possible
        target_x = max(self.spacing, target_x)
        target_y = max(self.spacing, target_y)
        
        # Ensure we don't push past the right/bottom edges
        if target_x + layout_w + self.spacing > self.canvas_width:
            target_x = self.canvas_width - layout_w - self.spacing
        if target_y + layout_h + self.spacing > self.canvas_height:
            target_y = self.canvas_height - layout_h - self.spacing
        
        dx = int(target_x - min_x)
        dy = int(target_y - min_y)
        
        # Apply translation
        for r in self.rectangles:
            r.x += dx
            r.y += dy
    
    def scale_to_fill_space(self):
        """Scale up the layout if there's too much empty space"""
        if not self.rectangles:
            return
        
        # Calculate current layout bounds
        min_x = min(r.x for r in self.rectangles)
        min_y = min(r.y for r in self.rectangles)
        max_right = max(r.right for r in self.rectangles)
        max_bottom = max(r.bottom for r in self.rectangles)
        
        current_width = max_right - min_x
        current_height = max_bottom - min_y
        
        # Calculate available space (leaving some margin)
        available_width = self.canvas_width - 2 * self.spacing
        available_height = self.canvas_height - 2 * self.spacing
        
        # Calculate scale factors
        scale_x = available_width / current_width if current_width > 0 else 1.0
        scale_y = available_height / current_height if current_height > 0 else 1.0
        
        # Use the smaller scale factor to maintain proportions
        scale_factor = min(scale_x, scale_y)
        
        # Only scale up if we can significantly improve space utilization
        if scale_factor > 1.2:  # Only scale if we can increase by at least 20%
            # Scale all rectangles around their center
            center_x = (min_x + max_right) / 2
            center_y = (min_y + max_bottom) / 2
            
            for r in self.rectangles:
                # Calculate relative position from center
                rel_x = r.x - center_x
                rel_y = r.y - center_y
                
                # Scale position and size
                r.x = int(center_x + rel_x * scale_factor)
                r.y = int(center_y + rel_y * scale_factor)
                r.width = int(r.width * scale_factor)
                r.height = int(r.height * scale_factor)
            
            # Re-center after scaling
            self.center_layout()

# Example usage and testing
def test_dynamic_layouts():
    """Test the dynamic layout system with different strategies"""
    canvas_width, canvas_height = 4000, 6000
    
    strategies = [
        # (PackingStrategy.BOTTOM_LEFT, "equal_area"),
        # (PackingStrategy.BEST_FIT, "balanced"),
        # (PackingStrategy.GOLDEN_RATIO, "golden_ratio"),
        (PackingStrategy.GENETIC, "hierarchy")
    ]
    
    for i, (strategy, size_strategy) in enumerate(strategies):
        print(f"\n--- Testing {strategy.value} with {size_strategy} sizing ---")
        
        generator = DynamicLayoutGenerator(
            canvas_width, canvas_height, 
            spacing=15, border_size=5
        )
        
        try:
            collage = generator.create_dynamic_collage(
                image_dir="cluade",
                output_path=f"dynamic_collage_{strategy.value}_{i+1}.jpg",
                strategy=strategy,
                size_strategy=size_strategy,
                bg_color=(248, 248, 248),
                border_color=(255, 255, 255)
            )
            print(f"✅ Successfully created {strategy.value} layout")
            
        except Exception as e:
            print(f"❌ Error with {strategy.value}: {str(e)}")

def generate_collages_incremental(image_dir: str, output_prefix: str, canvas_width: int, canvas_height: int,
                                   strategy: PackingStrategy = PackingStrategy.GENETIC, size_strategy: str = "hierarchy",
                                   bg_color=(248, 248, 248), border_color=(255, 255, 255),
                                   spacing=15, border_size=5,
                                   crop_focus="saliency", saliency_blend=0.6, edge_avoid=0.12, fill_full_page=True, treemap_boost=1.25):
    """Generate collages with 1 to n images from the directory, saving each as a separate file."""
    image_files = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    n = len(image_files)
    if n == 0:
        print("No images found in directory.")
        return
    for k in range(1, n + 1):
        print(f"\n--- Generating collage with {k} image(s) ---")
        # Create a temp folder with only the first k images as symlinks or copies
        temp_dir = os.path.join(image_dir, f"_temp_{k}")
        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir)
        # Remove any old files in temp_dir
        for f in os.listdir(temp_dir):
            os.remove(os.path.join(temp_dir, f))
        # Copy or symlink the first k images
        for fname in image_files[:k]:
            src = os.path.join(image_dir, fname)
            dst = os.path.join(temp_dir, fname)
            if not os.path.exists(dst):
                try:
                    # Try symlink first (works on most systems)
                    os.symlink(src, dst)
                except Exception:
                    # Fallback to copy
                    import shutil
                    shutil.copy2(src, dst)
        generator = DynamicLayoutGenerator(canvas_width, canvas_height, spacing=spacing, border_size=border_size)
        try:
            collage = generator.create_dynamic_collage(
                image_dir=temp_dir,
                output_path=f"{output_prefix}_{k}.jpg",
                strategy=strategy,
                size_strategy=size_strategy,
                bg_color=bg_color,
                border_color=border_color,
                crop_focus=crop_focus,
                saliency_blend=saliency_blend,
                edge_avoid=edge_avoid,
                fill_full_page=fill_full_page,
                treemap_boost=treemap_boost
            )
            print(f"✅ Successfully created collage with {k} image(s)")
        except Exception as e:
            print(f"❌ Error with {k} image(s): {str(e)}")
        # Clean up temp_dir after use
        for f in os.listdir(temp_dir):
            os.remove(os.path.join(temp_dir, f))
        os.rmdir(temp_dir)

if __name__ == "__main__":
    test_dynamic_layouts()
    # Generate incremental collages for all images in cluade
    generate_collages_incremental(
        image_dir="cluade",
        output_prefix="collage_incremental",
        canvas_width=4000,
        canvas_height=6000,
        strategy=PackingStrategy.GENETIC,
        size_strategy="hierarchy",
        bg_color=(248, 248, 248),
        border_color=(255, 255, 255),
        spacing=15,
        border_size=5,
        crop_focus="saliency",
        saliency_blend=0.6,
        edge_avoid=0.12,
        fill_full_page=True,
        treemap_boost=1.25
    )