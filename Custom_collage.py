import os
import numpy as np
from skimage import io, transform, img_as_ubyte
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import math

# Global background color variable - converts hex to RGB
GLOBAL_BG_COLOR = (255,255,255)  # AE8855 in RGB
COLLAGE_SIZE=(4000,6000)

# Utility: Add border to an image (with optional rounded corners)
def add_border(img, color, thickness=5, round_corners=False):
    h, w = img.shape[:2]
    
    # Handle both RGB and RGBA images
    img_mode = "RGBA" if img.shape[-1] == 4 else "RGB"
    
    # Create a new image with border
    new_w = w + 2 * thickness
    new_h = h + 2 * thickness
    border_img = Image.new(img_mode, (new_w, new_h), color if img_mode == "RGB" else (*color, 255))
    
    # Convert numpy array to PIL Image, ensuring correct mode
    if img_mode == "RGBA":
        img_pil = Image.fromarray(img, "RGBA")
    else:
        img_pil = Image.fromarray(img, "RGB")

    if round_corners:
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle([(0, 0), (w, h)], radius=20, fill=255)
        border_img.paste(img_pil, (thickness, thickness), mask)
    else:
        border_img.paste(img_pil, (thickness, thickness))

    return np.array(border_img)

# Layout 1: Standard Grid Layout (e.g., 2x2)
def create_grid_collage(image_dir, output_path, rows, cols, spacing, output_size,
                        border_size, border_color, bg_color):
    image_files = sorted([
        f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])[:rows * cols]

    if len(image_files) < rows * cols:
        raise ValueError("Not enough images for grid.")

    collage = np.full((output_size[1], output_size[0], 3), bg_color, dtype=np.uint8)
    cell_w = (output_size[0] - (cols - 1) * spacing) // cols
    cell_h = (output_size[1] - (rows - 1) * spacing) // rows

    for idx, file in enumerate(image_files):
        row, col = divmod(idx, cols)
        x = col * (cell_w + spacing)
        y = row * (cell_h + spacing)

        img = io.imread(os.path.join(image_dir, file))
        
        # Resize to fit within cell (accounting for border)
        target_w = cell_w - 2 * border_size
        target_h = cell_h - 2 * border_size
        img = transform.resize(img, (target_h, target_w), preserve_range=True, anti_aliasing=True, order=3).astype(np.uint8)
        
        # Add border
        img_with_border = add_border(img, border_color, border_size)
        
        # Handle RGBA to RGB conversion if needed
        if len(img_with_border.shape) > 2 and img_with_border.shape[2] == 4:
            alpha = img_with_border[:, :, 3:4] / 255.0
            rgb_img = np.full((*img_with_border.shape[:2], 3), bg_color, dtype=np.uint8)
            for i in range(3):
                rgb_img[:, :, i] = (img_with_border[:, :, i] * alpha[:, :, 0] + 
                                  bg_color[i] * (1 - alpha[:, :, 0])).astype(np.uint8)
            img_with_border = rgb_img
        
        # Ensure proper dimensions and paste
        h, w = img_with_border.shape[:2]
        end_y = min(y + h, y + cell_h)
        end_x = min(x + w, x + cell_w)
        
        collage[y:end_y, x:end_x] = img_with_border[:end_y-y, :end_x-x, :3]

    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# Layout 2: Designer 2-Top + 1-Full-Bottom Layout
def create_designer_layout(image_dir, output_path, output_size,
                           spacing=10, border_size=5, border_color=(0, 0, 0), bg_color=(255, 255, 255)):
    image_files = sorted([
        f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])[:3]
    if len(image_files) < 3:
        raise ValueError("Need at least 3 images for designer layout.")

    collage = np.full((output_size[1], output_size[0], 3), bg_color, dtype=np.uint8)

    top_h = int(output_size[1] * 0.45)
    bottom_h = output_size[1] - top_h - spacing
    top_w = (output_size[0] - spacing) // 2

    # Top images
    for i in range(2):
        img = io.imread(os.path.join(image_dir, image_files[i]))
        
        # Resize to fit within cell (accounting for border)
        target_w = top_w - 2 * border_size
        target_h = top_h - 2 * border_size
        img = transform.resize(img, (target_h, target_w), preserve_range=True, anti_aliasing=True, order=3).astype(np.uint8)
        
        # Add border
        img_with_border = add_border(img, border_color, border_size)
        
        # Handle RGBA to RGB conversion if needed
        if len(img_with_border.shape) > 2 and img_with_border.shape[2] == 4:
            alpha = img_with_border[:, :, 3:4] / 255.0
            rgb_img = np.full((*img_with_border.shape[:2], 3), bg_color, dtype=np.uint8)
            for j in range(3):
                rgb_img[:, :, j] = (img_with_border[:, :, j] * alpha[:, :, 0] + 
                                   bg_color[j] * (1 - alpha[:, :, 0])).astype(np.uint8)
            img_with_border = rgb_img
        
        # Paste image
        x = i * (top_w + spacing)
        h, w = img_with_border.shape[:2]
        end_y = min(h, top_h)
        end_x = min(w, top_w)
        
        collage[0:end_y, x:x + end_x] = img_with_border[:end_y, :end_x, :3]

    # Bottom full-width image
    img = io.imread(os.path.join(image_dir, image_files[2]))
    
    # Resize to fit within cell (accounting for border)
    target_w = output_size[0] - 2 * border_size
    target_h = bottom_h - 2 * border_size
    img = transform.resize(img, (target_h, target_w), preserve_range=True).astype(np.uint8)
    
    # Add border
    img_with_border = add_border(img, border_color, border_size)
    
    # Handle RGBA to RGB conversion if needed
    if len(img_with_border.shape) > 2 and img_with_border.shape[2] == 4:
        alpha = img_with_border[:, :, 3:4] / 255.0
        rgb_img = np.full((*img_with_border.shape[:2], 3), bg_color, dtype=np.uint8)
        for j in range(3):
            rgb_img[:, :, j] = (img_with_border[:, :, j] * alpha[:, :, 0] + 
                               bg_color[j] * (1 - alpha[:, :, 0])).astype(np.uint8)
        img_with_border = rgb_img
    
    # Paste bottom image
    h, w = img_with_border.shape[:2]
    start_y = top_h + spacing
    end_y = min(start_y + h, output_size[1])
    end_x = min(w, output_size[0])
    
    collage[start_y:end_y, 0:end_x] = img_with_border[:end_y-start_y, :end_x, :3]

    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# Layout 3: 3x3 with Center Cell Text (Vintage Style)
def create_3x3_with_center_text(image_dir, output_path, output_size,
                                spacing=10, border_size=5, border_color=(120, 150, 255),
                                bg_color=(240, 240, 240), center_text="Location", font_path=None):
    grid_rows, grid_cols = 3, 3
    image_files = sorted([
        f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])[:8]  # We need only 8 images now (not including center)

    if len(image_files) < 8:
        raise ValueError("Need at least 8 images for this 3x3 layout with center text.")

    collage = np.full((output_size[1], output_size[0], 3), bg_color, dtype=np.uint8)
    cell_w = (output_size[0] - (grid_cols - 1) * spacing) // grid_cols
    cell_h = (output_size[1] - (grid_rows - 1) * spacing) // grid_rows

    img_index = 0
    for idx in range(9):
        row = idx // grid_cols
        col = idx % grid_cols
        x = col * (cell_w + spacing)
        y = row * (cell_h + spacing)

        # For center cell, create a vintage-style text cell
        if row == 1 and col == 1:  # center cell
            # Create a vintage background with gradient effect
            center_cell = np.full((cell_h, cell_w, 3), (250, 245, 235), dtype=np.uint8)  # Cream background
            
            # Convert to PIL Image for text drawing
            pil_img = Image.fromarray(center_cell)
            draw = ImageDraw.Draw(pil_img)
            
            # Add vintage paper texture effect (subtle noise)
            for i in range(0, cell_h, 3):
                for j in range(0, cell_w, 3):
                    noise = np.random.randint(-10, 11)  # Fixed range
                    old_color = center_cell[i, j].astype(np.int16)  # Convert to int16 to prevent overflow
                    new_color = np.clip(old_color + noise, 0, 255).astype(np.uint8)  # Clip and convert back
                    center_cell[i, j] = new_color
            
            pil_img = Image.fromarray(center_cell)
            draw = ImageDraw.Draw(pil_img)
            
            # Try to load a serif font for vintage look - with a larger size
            font_size = min(150, int(cell_w // (len(center_text) * 0.4)))  # Increased size factor from 0.7 to 0.4
            font_size = max(80, font_size)  # Don't go smaller than 80pt (increased from 16pt)
            
            try:
                if font_path and os.path.exists(font_path):
                    font = ImageFont.truetype(font_path, font_size)
                else:
                    # Try common serif fonts
                    try:
                        font = ImageFont.truetype("times.ttf", font_size)
                    except:
                        try:
                            font = ImageFont.truetype("Georgia.ttf", font_size)
                        except:
                            try:
                                font = ImageFont.truetype("serif.ttf", font_size)
                            except:
                                font = ImageFont.load_default()
            except:
                font = ImageFont.load_default()
            
            # Calculate text position for center alignment
            try:
                bbox = draw.textbbox((0, 0), center_text, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            except AttributeError:
                try:
                    text_w, text_h = draw.textsize(center_text, font=font)
                except:
                    text_w, text_h = font.getsize(center_text)
            
            # Position text in center with better spacing for larger font
            # Center horizontally and vertically
            pos = ((cell_w - text_w) // 2, (cell_h - text_h) // 2)
            
            # Remove the shadow - delete these lines
            # shadow_offset = 2
            # draw.text((pos[0] + shadow_offset, pos[1] + shadow_offset), center_text, 
            #          font=font, fill=(180, 150, 120))  # Shadow color
            
            # Main text in vintage brown/sepia - keep only this
            draw.text(pos, center_text, font=font, fill=(101, 67, 33))  # Vintage brown
            
            # Add decorative vintage elements
            # Top and bottom lines - positioned to frame the text nicely with more space for larger font
            line_margin = int(cell_w * 0.15)  # Make lines longer - 70% of cell width
            line_y_top = pos[1] - 40  # Increased spacing above text
            line_y_bottom = pos[1] + text_h + 30  # Increased spacing below text
            
            # Calculate line start and end positions to be centered
            line_start_x = (cell_w - (cell_w - 2 * line_margin)) // 2
            line_end_x = cell_w - line_start_x
            
            draw.line([(line_start_x, line_y_top), (line_end_x, line_y_top)], 
                     fill=(160, 130, 98), width=1)  # Thinner lines
            draw.line([(line_start_x, line_y_bottom), (line_end_x, line_y_bottom)], 
                     fill=(160, 130, 98), width=1)
            
            # Small decorative diamonds at the corners of text area
            diamond_size = 3
            diamond_color = (160, 130, 98)
            
            # Top corners
            draw.polygon([(line_margin - 5, line_y_top - diamond_size), 
                         (line_margin - 5 - diamond_size, line_y_top), 
                         (line_margin - 5, line_y_top + diamond_size), 
                         (line_margin - 5 + diamond_size, line_y_top)], 
                        fill=diamond_color)
            
            draw.polygon([(cell_w - line_margin + 5, line_y_top - diamond_size), 
                         (cell_w - line_margin + 5 - diamond_size, line_y_top), 
                         (cell_w - line_margin + 5, line_y_top + diamond_size), 
                         (cell_w - line_margin + 5 + diamond_size, line_y_top)], 
                        fill=diamond_color)
            
            # Convert back to numpy array - NO BORDER for center cell
            img_to_insert = np.array(pil_img)
            
        else:
            # For other cells, place images with borders as usual
            img = io.imread(os.path.join(image_dir, image_files[img_index]))
            
            # Resize to fit within cell (accounting for border)
            target_w = cell_w - 2 * border_size
            target_h = cell_h - 2 * border_size
            img = transform.resize(img, (target_h, target_w), preserve_range=True, anti_aliasing=True, order=3).astype(np.uint8)
            
            # Add border
            img_with_border = add_border(img, border_color, border_size, round_corners=False)
            
            # Handle RGBA to RGB conversion if needed
            if len(img_with_border.shape) > 2 and img_with_border.shape[2] == 4:
                alpha = img_with_border[:, :, 3:4] / 255.0
                rgb_img = np.full((*img_with_border.shape[:2], 3), bg_color, dtype=np.uint8)
                for i in range(3):
                    rgb_img[:, :, i] = (img_with_border[:, :, i] * alpha[:, :, 0] + 
                                      bg_color[i] * (1 - alpha[:, :, 0])).astype(np.uint8)
                img_with_border = rgb_img
            
            # Ensure proper dimensions
            h, w = img_with_border.shape[:2]
            img_to_insert = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            img_to_insert[:min(h, cell_h), :min(w, cell_h), :] = img_with_border[:min(h, cell_h), :min(w, cell_h), :3]
            
            img_index += 1
        
        collage[y:y + cell_h, x:x + cell_w] = img_to_insert

    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# ========================
# NEW LAYOUTS SECTION
# ========================

# new layout . 
# ...existing code...

# ================
# Auto-Pack Layout (Squarified Treemap + Cover fit)
# ================

def _read_image_size(path):
    """Fast size read via PIL."""
    with Image.open(path) as im:
        return im.size  # (w, h)

def _alpha_to_rgb(img_np, bg_color):
    """Composite RGBA onto bg_color. Input: np array."""
    if img_np.ndim == 3 and img_np.shape[2] == 4:
        alpha = (img_np[:, :, 3:4].astype(np.float32)) / 255.0
        out = np.empty((*img_np.shape[:2], 3), dtype=np.uint8)
        for c in range(3):
            out[:, :, c] = (img_np[:, :, c] * alpha[:, :, 0] + bg_color[c] * (1 - alpha[:, :, 0])).astype(np.uint8)
        return out
    if img_np.ndim == 2:
        return np.stack([img_np]*3, axis=-1)
    if img_np.ndim == 3 and img_np.shape[2] == 3:
        return img_np
    # Fallback
    return img_np[:, :, :3]

def _resize_cover_pil(img_np, dst_w, dst_h):
    """Cover fit with center crop, high-quality."""
    pil = Image.fromarray(img_np)
    src_w, src_h = pil.size
    if src_w == 0 or src_h == 0 or dst_w <= 0 or dst_h <= 0:
        return np.zeros((max(dst_h,0), max(dst_w,0), 3), dtype=np.uint8)

    scale = max(dst_w / src_w, dst_h / src_h)
    new_w = max(1, int(math.ceil(src_w * scale)))
    new_h = max(1, int(math.ceil(src_h * scale)))
    pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

    left = max(0, (new_w - dst_w) // 2)
    top = max(0, (new_h - dst_h) // 2)
    pil = pil.crop((left, top, left + dst_w, top + dst_h))
    return np.array(pil, dtype=np.uint8)

def _squarify(weights, x, y, w, h):
    """
    Squarified treemap: returns list of rects (x, y, width, height).
    weights are assumed to already sum to w*h.
    """
    rects = []

    def worst(row, side):
        if not row:
            return float('inf')
        s = sum(row)
        r_max = max(row)
        r_min = min(row)
        side2 = side * side
        return max((side2 * r_max) / (s * s), (s * s) / (side2 * r_min))

    def layout_row(row, x, y, w, h, horizontal):
        s = sum(row)
        if horizontal:
            row_h = s / w
            cx = x
            for r in row:
                rw = r / row_h
                rects.append((cx, y, rw, row_h))
                cx += rw
            return x, y + row_h, w, h - row_h
        else:
            col_w = s / h
            cy = y
            for r in row:
                rh = r / col_w
                rects.append((x, cy, col_w, rh))
                cy += rh
            return x + col_w, y, w - col_w, h

    W, H = w, h
    weights = list(weights)
    # Process by descending weight for better squareness
    weights.sort(reverse=True)

    x0, y0, w0, h0 = x, y, w, h
    row = []
    while weights:
        side = min(w0, h0)
        nxt = weights[0]
        if not row or worst(row + [nxt], side) <= worst(row, side):
            row.append(nxt)
            weights.pop(0)
            if not weights:
                # place the last row
                horizontal = w0 >= h0
                x0, y0, w0, h0 = layout_row(row, x0, y0, w0, h0, horizontal)
                row = []
        else:
            horizontal = w0 >= h0
            x0, y0, w0, h0 = layout_row(row, x0, y0, w0, h0, horizontal)
            row = []
    # Clip and round to pixels
    out = []
    for (rx, ry, rw, rh) in rects:
        ix = int(round(rx))
        iy = int(round(ry))
        iw = int(round(rw))
        ih = int(round(rh))
        out.append((ix, iy, max(0, iw), max(0, ih)))
    return out

def _apply_gutter(rects, spacing, bbox):
    """Inset each rect by spacing/2; maintains single spacing between neighbors."""
    if spacing <= 0:
        return rects
    g = spacing / 2.0
    bx, by, bw, bh = bbox
    out = []
    for (x, y, w, h) in rects:
        nx = int(round(x + g))
        ny = int(round(y + g))
        nw = int(round(w - 2*g))
        nh = int(round(h - 2*g))
        # keep within bbox
        nx = max(bx, nx)
        ny = max(by, ny)
        nw = max(0, min(nx + nw, bx + bw) - nx)
        nh = max(0, min(ny + nh, by + bh) - ny)
        out.append((nx, ny, nw, nh))
    return out

def create_auto_packed_collage(
    image_dir,
    output_path,
    output_size,
    spacing=0,
    weight_mode="area",  # "area" or "equal"
    bg_color=(255, 255, 255)
):
    """
    Template-free auto-pack:
    - Tiles the output completely with a squarified treemap (no gaps in tiling).
    - Each image is placed with cover scaling (keeps aspect, minimal crop) so there is no empty space.
    - spacing adds uniform gutters (0 for tight packing).
    - weight_mode:
        - "area": weight ~ original image pixel area (bigger images get bigger tiles)
        - "equal": all images equal weight
    """
    files = [f for f in sorted(os.listdir(image_dir)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not files:
        raise ValueError("No images found.")

    W, H = output_size
    # Read sizes and compute weights
    sizes = []
    for f in files:
        try:
            w, h = _read_image_size(os.path.join(image_dir, f))
            if w <= 0 or h <= 0:
                continue
            sizes.append((f, w, h))
        except Exception:
            continue
    if not sizes:
        raise ValueError("Failed to read image sizes.")

    if weight_mode == "equal":
        weights = [1.0] * len(sizes)
    else:
        # area mode
        weights = [w * h for (_, w, h) in sizes]

    # Normalize weights to total area
    total_area = W * H
    wsum = sum(weights)
    if wsum <= 0:
        weights = [1.0] * len(sizes)
        wsum = len(sizes)
    norm_weights = [total_area * (w_i / wsum) for w_i in weights]

    # Build treemap rects
    rects = _squarify(norm_weights, 0, 0, W, H)
    rects = _apply_gutter(rects, spacing, (0, 0, W, H))

    # Prepare collage canvas
    collage = np.full((H, W, 3), bg_color, dtype=np.uint8)

    # Place each image with cover fit
    for (idx, (fname, _, _)) in enumerate(sizes):
        if idx >= len(rects):
            break
        x, y, rw, rh = rects[idx]
        if rw <= 0 or rh <= 0:
            continue

        img = io.imread(os.path.join(image_dir, fname))
        img = _alpha_to_rgb(img, bg_color)

        # Cover fit and paste
        fitted = _resize_cover_pil(img, rw, rh)
        # Paste safely within bounds
        y2 = min(H, y + rh)
        x2 = min(W, x + rw)
        sub = fitted[: y2 - y, : x2 - x, :3]
        collage[y:y2, x:x2] = sub

    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis("off")
    plt.show()

# ...existing code...

# Layout 5: Magazine Style Layout (Mixed sizes)
def create_magazine_layout(image_dir, output_path, output_size,
                          spacing=8, border_size=4, border_color=(220, 220, 220), bg_color=(255, 255, 255)):
    """Creates a magazine-style layout with mixed image sizes"""
    image_files = sorted([
        f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])[:5]
    
    if len(image_files) < 5:
        raise ValueError("Need at least 5 images for magazine layout.")
    
    collage = np.full((output_size[1], output_size[0], 3), bg_color, dtype=np.uint8)
    
    # Define layout regions - removed the slimmest image region (bottom-left)
    regions = [
        (0, 0, output_size[0]//2 - spacing//2, output_size[1]//2 - spacing//2),  # Top-left (large)
        (output_size[0]//2 + spacing//2, 0, output_size[0], output_size[1]//3 - spacing//2),  # Top-right (medium)
        (output_size[0]//2 + spacing//2, output_size[1]//3 + spacing//2, output_size[0], 2*output_size[1]//3 - spacing//2),  # Middle-right
        (output_size[0]//2 + spacing//2, 2*output_size[1]//3 + spacing//2, output_size[0], output_size[1]),  # Bottom-right
        (0, output_size[1]//2 + spacing//2, output_size[0]//2 - spacing//2, output_size[1])  # Bottom-left (expanded to replace both slim images)
    ]
    
    for i, (x1, y1, x2, y2) in enumerate(regions):
        if i >= len(image_files):
            break
            
        img = io.imread(os.path.join(image_dir, image_files[i]))
        target_w = x2 - x1 - 2 * border_size
        target_h = y2 - y1 - 2 * border_size
        img = transform.resize(img, (target_h, target_w), preserve_range=True, anti_aliasing=True, order=3).astype(np.uint8)
        img_with_border = add_border(img, border_color, border_size)
        
        # Handle RGBA to RGB conversion if needed
        if len(img_with_border.shape) > 2 and img_with_border.shape[2] == 4:
            alpha = img_with_border[:, :, 3:4] / 255.0
            rgb_img = np.full((*img_with_border.shape[:2], 3), bg_color, dtype=np.uint8)
            for j in range(3):
                rgb_img[:, :, j] = (img_with_border[:, :, j] * alpha[:, :, 0] + 
                                   bg_color[j] * (1 - alpha[:, :, 0])).astype(np.uint8)
            img_with_border = rgb_img
        
        h, w = img_with_border.shape[:2]
        collage[y1:y1+h, x1:x1+w] = img_with_border[:, :, :3]
    
    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# Layout 6: Polaroid Stack Layout
def create_polaroid_stack(image_dir, output_path, output_size,
                         spacing=15, border_size=20, border_color=(255, 255, 255), bg_color=(245, 245, 245)):
    """Creates a scattered polaroid-style layout"""
    image_files = sorted([
        f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])[:5]
    
    if len(image_files) < 5:
        raise ValueError("Need at least 5 images for polaroid stack.")
    
    collage = np.full((output_size[1], output_size[0], 3), bg_color, dtype=np.uint8)
    
    # Polaroid positions and rotations
    positions = [
        (output_size[0]//4, output_size[1]//4, -15),
        (output_size[0]//2, output_size[1]//6, 10),
        (3*output_size[0]//4, output_size[1]//3, -8),
        (output_size[0]//3, 2*output_size[1]//3, 12),
        (2*output_size[0]//3, 3*output_size[1]//4, -5)
    ]
    
    # Increase the size of each polaroid for better image quality
    polaroid_size = min(output_size) // 3  # Increased from // 4 for better quality
    
    for i, (pos_x, pos_y, rotation) in enumerate(positions):
        if i >= len(image_files):
            break
            
        img = io.imread(os.path.join(image_dir, image_files[i]))
        
        # Handle RGBA to RGB conversion if needed for original image
        if len(img.shape) > 2 and img.shape[2] == 4:
            # Create a white background
            rgb_img = np.full((*img.shape[:2], 3), (255, 255, 255), dtype=np.uint8)
            # Apply alpha blending
            alpha = img[:, :, 3:4] / 255.0
            for j in range(3):
                rgb_img[:, :, j] = (img[:, :, j] * alpha[:, :, 0] + 
                                    255 * (1 - alpha[:, :, 0])).astype(np.uint8)
            img = rgb_img
        
        # Create polaroid with white border and bottom text area
        polaroid_h = polaroid_size + border_size * 3  # Extra space for bottom text area
        polaroid_w = polaroid_size + border_size * 2
        
        # Improved resizing with better quality preservation - using PIL for resizing
        img_pil = Image.fromarray(img if len(img.shape) <= 3 else img[:, :, :3])
        img_pil = img_pil.resize((polaroid_size, polaroid_size), Image.Resampling.LANCZOS)
        img = np.array(img_pil)
        
        # Create polaroid background
        polaroid = np.full((polaroid_h, polaroid_w, 3), border_color, dtype=np.uint8)
        
        # Place image
        polaroid[border_size:border_size+polaroid_size, border_size:border_size+polaroid_size] = img[:, :, :3]
        
        # Convert to PIL for rotation with high quality
        pil_img = Image.fromarray(polaroid)
        # Use higher quality rotation with BICUBIC resampling
        rotated = pil_img.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=tuple(bg_color))
        rotated_np = np.array(rotated)
        
        # Place on collage - center properly
        h, w = rotated_np.shape[:2]
        y1 = max(0, pos_y - h//2)
        y2 = min(output_size[1], pos_y + h//2)
        x1 = max(0, pos_x - w//2)
        x2 = min(output_size[0], pos_x + w//2)
        
        # Create mask for blending - more precise approach
        mask = np.all(rotated_np != bg_color, axis=2)
        # Only replace pixels where mask is True to avoid artifacts
        collage[y1:y2, x1:x2][mask[:y2-y1, :x2-x1]] = rotated_np[:y2-y1, :x2-x1][mask[:y2-y1, :x2-x1]]
    
    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()



# Layout 10: Pinterest-Style Masonry Layout
def create_masonry_layout(image_dir, output_path, output_size, columns=3,
                         spacing=10, border_size=5, border_color=(255, 255, 255), bg_color=(248, 248, 248)):
    """Creates a Pinterest-style masonry layout with varying heights"""
    image_files = sorted([
        f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])[:9]
    
    if len(image_files) < 9:
        raise ValueError("Need at least 9 images for masonry layout.")
    
    collage = np.full((output_size[1], output_size[0], 3), bg_color, dtype=np.uint8)
    
    # Calculate column width
    col_width = (output_size[0] - (columns + 1) * spacing) // columns
    
    # Track current y position for each column
    col_heights = [spacing] * columns
    
    # Predefined height ratios for variety
    height_ratios = [1.2, 0.8, 1.5, 1.0, 1.3, 0.9, 1.1, 1.4, 0.7]
    
    for i, file in enumerate(image_files):
        if i >= len(height_ratios):
            break
            
        # Find column with minimum height
        col = col_heights.index(min(col_heights))
        
        img = io.imread(os.path.join(image_dir, file))
        
        # Calculate image height based on ratio
        base_height = col_width
        img_height = int(base_height * height_ratios[i])
        
        # Resize image
        target_w = col_width - 2 * border_size
        target_h = img_height - 2 * border_size
        img = transform.resize(img, (target_h, target_w), preserve_range=True, anti_aliasing=True, order=3).astype(np.uint8)
        
        # Add border with square corners (no rounded corners)
        img_with_border = add_border(img, border_color, border_size, round_corners=False)
        
        # Handle RGBA to RGB conversion if needed
        if len(img_with_border.shape) > 2 and img_with_border.shape[2] == 4:
            alpha = img_with_border[:, :, 3:4] / 255.0
            rgb_img = np.full((*img_with_border.shape[:2], 3), bg_color, dtype=np.uint8)
            for j in range(3):
                rgb_img[:, :, j] = (img_with_border[:, :, j] * alpha[:, :, 0] + 
                                   bg_color[j] * (1 - alpha[:, :, 0])).astype(np.uint8)
            img_with_border = rgb_img
        
        # Calculate position
        x = spacing + col * (col_width + spacing)
        y = col_heights[col]
        
        # Place image
        h, w = img_with_border.shape[:2]
        if y + h <= output_size[1]:
            collage[y:y+h, x:x+w] = img_with_border[:, :, :3]
            col_heights[col] += h + spacing
    
    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# ========================
# ✅ Example Usage Section (Updated with New Layouts)
# ========================

if __name__ == "__main__":
    # # Original layouts
    # print("Creating Grid Layout...")
    # create_grid_collage(
    #     image_dir="images",
    #     output_path="collage_grid_2x2.jpg",
    #     rows=2, cols=2,
    #     spacing=10,
    #     output_size=COLLAGE_SIZE,
    #     border_size=5,
    #     border_color=(255, 255, 255),
    #     bg_color=GLOBAL_BG_COLOR
    # )

    # print("Creating Designer Layout...")
    # create_designer_layout(
    #     image_dir="images",
    #     output_path="collage_designer.jpg",
    #     output_size=COLLAGE_SIZE,
    #     spacing=10,
    #     border_size=5,
    #     border_color=(255, 255, 255),
    #     bg_color=GLOBAL_BG_COLOR
    # )

    # print("Creating 3x3 with Center Text...")
    # create_3x3_with_center_text(
    #     image_dir="images",
    #     output_path="collage_3x3_text.jpg",
    #     output_size=COLLAGE_SIZE,
    #     spacing=10,
    #     border_size=5,
    #     border_color=(255, 255, 255),
    #     bg_color=GLOBAL_BG_COLOR,
    #     center_text="Santorini, Greece",
    #     font_path="EagleHorizonP.ttf"
    # )

    # # New layouts


    # print("Creating Magazine Layout...")
    # create_magazine_layout(
    #     image_dir="images",
    #     output_path="collage_magazine.jpg",
    #     output_size=COLLAGE_SIZE,  # Using the requested dimensions
    #     spacing=8,
    #     border_size=4,
    #     border_color=(255, 255, 255),
    #     bg_color=GLOBAL_BG_COLOR
    # )

    # print("Creating Polaroid Stack...")
    # create_polaroid_stack(
    #     image_dir="images",
    #     output_path="collage_polaroid.jpg",
    #     output_size=COLLAGE_SIZE,  # Using the requested dimensions
    #     spacing=15,
    #     border_size=20,
    #     border_color=(178, 190, 181),
    #     bg_color=GLOBAL_BG_COLOR
    # )

    # print("Creating Masonry Layout...")
    # create_masonry_layout(
    #     image_dir="images",
    #     output_path="collage_masonry.jpg",
    #     output_size=COLLAGE_SIZE,  # Using the requested dimensions
    #     columns=3,
    #     spacing=10,
    #     border_size=5,
    #     border_color=(255, 255, 255),
    #     bg_color=GLOBAL_BG_COLOR
    # )
    # ...existing code...
    print("Creating Auto-Packed Layout...")
    create_auto_packed_collage(
        image_dir="cluade",
        output_path="collage_auto_packed.jpg",
        output_size=COLLAGE_SIZE,
        spacing=0,              # set >0 for gutters
        weight_mode="area",     # or "equal"
        bg_color=GLOBAL_BG_COLOR
    )
    # ...existing code...

    print("All collages created successfully!")