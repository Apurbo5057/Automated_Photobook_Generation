import os
import numpy as np
from skimage import io, transform, img_as_ubyte
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont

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
            
            # Try to load a serif font for vintage look - with a more appropriate size
            font_size = min(28, int(cell_w // (len(center_text) * 0.7)))  # Adjust size based on text length and cell width
            font_size = max(16, font_size)  # Don't go smaller than 16pt
            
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
            
            # Make text smaller and position it properly
            # Adjust vertical position to be slightly above center
            pos = ((cell_w - text_w) // 2, (cell_h - text_h) // 2 - 10)
            
            # Add vintage-style drop shadow
            shadow_offset = 2
            draw.text((pos[0] + shadow_offset, pos[1] + shadow_offset), center_text, 
                     font=font, fill=(180, 150, 120))  # Shadow color
            
            # Main text in vintage brown/sepia
            draw.text(pos, center_text, font=font, fill=(101, 67, 33))  # Vintage brown
            
            # Add decorative vintage elements
            # Top and bottom lines - positioned to frame the text nicely
            line_margin = int(cell_w * 0.25)  # Make lines shorter - only 50% of cell width
            line_y_top = pos[1] - 15
            line_y_bottom = pos[1] + text_h + 10
            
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
            img_to_insert[:min(h, cell_h), :min(w, cell_w), :] = img_with_border[:min(h, cell_h), :min(w, cell_w), :3]
            
            img_index += 1
        
        collage[y:y + cell_h, x:x + cell_w] = img_to_insert

    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# ========================
# ✅ Example Usage Section
# ========================

# 1. Standard Grid (2x2) - No black borders
create_grid_collage(
    image_dir="images",
    output_path="collage_grid_2x2.jpg",
    rows=2, cols=2,
    spacing=10,
    output_size=(530, 600),
    border_size=5,
    border_color=(200, 200, 200),  # Light gray border instead of black
    bg_color=(240, 240, 240)
)

# 2. Designer Layout - No black borders
create_designer_layout(
    image_dir="images",
    output_path="collage_designer.jpg",
    output_size=(530, 600),
    spacing=10,
    border_size=5,
    border_color=(255, 165, 0),  # Orange
    bg_color=(255, 255, 255)
)

# 3. 3x3 with Vintage Center Text (no border on center cell)
create_3x3_with_center_text(
    image_dir="images",
    output_path="collage_3x3_text.jpg",
    output_size=(530, 600),
    spacing=10,
    border_size=5,
    border_color=(147, 112, 219),  # Medium Purple
    bg_color=(245, 245, 245),
    center_text="Santorini, Greece",
    font_path="EagleHorizonP.ttf"
)