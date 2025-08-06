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
    border_img = Image.new(img_mode, (w, h), color if img_mode == "RGB" else (*color, 255))
    
    # Convert numpy array to PIL Image, ensuring correct mode
    if img_mode == "RGBA":
        img_pil = Image.fromarray(img, "RGBA")
    else:
        img_pil = Image.fromarray(img, "RGB")

    if round_corners:
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle([(0, 0), (w, h)], radius=20, fill=255)
        border_img.paste(img_pil, (0, 0), mask)
    else:
        border_img.paste(img_pil)

    return np.array(border_img)

# Utility: Add stylish text in the center of an image
def draw_text_on_image(img, text, font_size=24, font_path=None):
    # Handle both RGB and RGBA images
    img_mode = "RGBA" if img.shape[-1] == 4 else "RGB"
    pil_img = Image.fromarray(img, img_mode)
    draw = ImageDraw.Draw(pil_img)

    try:
        if font_path and os.path.exists(font_path):
            font = ImageFont.truetype(font_path, font_size)
        else:
            font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    
    # Use getbbox instead of textsize which is deprecated
    try:
        # For newer PIL versions
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except AttributeError:
        # Fallback for older PIL versions
        try:
            text_w, text_h = draw.textsize(text, font=font)
        except:
            text_w, text_h = font.getsize(text)
    
    pos = ((img.shape[1] - text_w) // 2, (img.shape[0] - text_h) // 2)
    draw.text(pos, text, font=font, fill=(80, 80, 80))  # Stylish gray text
    return np.array(pil_img)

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
        img = transform.resize(img, (cell_h - 2 * border_size, cell_w - 2 * border_size), preserve_range=True).astype(np.uint8)
        # Skip img_as_ubyte since we've already converted to uint8
        img = add_border(img, border_color, border_size)
        
        # Ensure we handle RGBA images correctly by converting to RGB when needed
        if len(img.shape) > 2 and img.shape[2] == 4:  # RGBA image
            # Create RGB version by alpha blending with background
            alpha = img[:, :, 3:4] / 255.0
            rgb_img = np.full((*img.shape[:2], 3), bg_color, dtype=np.uint8)
            for i in range(3):  # Blend each RGB channel
                rgb_img[:, :, i] = (img[:, :, i] * alpha[:, :, 0] + 
                                  bg_color[i] * (1 - alpha[:, :, 0])).astype(np.uint8)
            img = rgb_img
            
        # Ensure cell_w and cell_h match the image dimensions
        h, w = img.shape[:2]
        img_to_insert = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        img_to_insert[:h, :w, :] = img[:, :, :3]  # Only take RGB channels
        
        collage[y:y + cell_h, x:x + cell_w] = img_to_insert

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
        img = transform.resize(img, (top_h - 2 * border_size, top_w - 2 * border_size), preserve_range=True).astype(np.uint8)
        # Skip img_as_ubyte since we've already converted to uint8
        img = add_border(img, border_color, border_size)
        
        # Ensure we handle RGBA images correctly
        if len(img.shape) > 2 and img.shape[2] == 4:  # RGBA image
            # Create RGB version by alpha blending with background
            alpha = img[:, :, 3:4] / 255.0
            rgb_img = np.full((*img.shape[:2], 3), bg_color, dtype=np.uint8)
            for j in range(3):  # Blend each RGB channel
                rgb_img[:, :, j] = (img[:, :, j] * alpha[:, :, 0] + 
                                   bg_color[j] * (1 - alpha[:, :, 0])).astype(np.uint8)
            img = rgb_img
        
        # Create properly sized image to insert
        h, w = img.shape[:2]
        img_to_insert = np.zeros((top_h, top_w, 3), dtype=np.uint8)
        img_to_insert[:h, :w, :] = img[:, :, :3]  # Only take RGB channels
        
        x = i * (top_w + spacing)
        collage[0:top_h, x:x + top_w] = img_to_insert

    # Bottom full-width image
    img = io.imread(os.path.join(image_dir, image_files[2]))
    img = transform.resize(img, (bottom_h - 2 * border_size, output_size[0] - 2 * border_size), preserve_range=True).astype(np.uint8)
    # Skip img_as_ubyte since we've already converted to uint8
    img = add_border(img, border_color, border_size)
    
    # Ensure we handle RGBA images correctly
    if len(img.shape) > 2 and img.shape[2] == 4:  # RGBA image
        # Create RGB version by alpha blending with background
        alpha = img[:, :, 3:4] / 255.0
        rgb_img = np.full((*img.shape[:2], 3), bg_color, dtype=np.uint8)
        for j in range(3):  # Blend each RGB channel
            rgb_img[:, :, j] = (img[:, :, j] * alpha[:, :, 0] + 
                               bg_color[j] * (1 - alpha[:, :, 0])).astype(np.uint8)
        img = rgb_img
    
    # Create properly sized image to insert
    h, w = img.shape[:2]
    img_to_insert = np.zeros((bottom_h, output_size[0], 3), dtype=np.uint8)
    img_to_insert[:h, :w, :] = img[:, :, :3]  # Only take RGB channels
    
    collage[top_h + spacing:, 0:output_size[0]] = img_to_insert

    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# Layout 3: 3x3 with Center Cell Text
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

        # For center cell, create a text-only cell
        if row == 1 and col == 1:  # center cell
            # Create a plain background for the center cell
            center_cell = np.full((cell_h, cell_w, 3), bg_color, dtype=np.uint8)
            
            # Convert to PIL Image for text drawing
            pil_img = Image.fromarray(center_cell)
            draw = ImageDraw.Draw(pil_img)
            
            try:
                if font_path and os.path.exists(font_path):
                    font = ImageFont.truetype(font_path, 36)  # Larger font for center text
                else:
                    font = ImageFont.truetype("arial.ttf", 36)
            except:
                font = ImageFont.load_default()
            
            # Calculate text position
            try:
                # For newer PIL versions
                bbox = draw.textbbox((0, 0), center_text, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            except AttributeError:
                # Fallback for older PIL versions
                try:
                    text_w, text_h = draw.textsize(center_text, font=font)
                except:
                    text_w, text_h = font.getsize(center_text)
            
            pos = ((cell_w - text_w) // 2, (cell_h - text_h) // 2)
            draw.text(pos, center_text, font=font, fill=(80, 80, 80))  # Dark gray text
            
            # Add a decorative border around the center text cell
            draw.rectangle([(border_size, border_size), 
                           (cell_w - border_size - 1, cell_h - border_size - 1)], 
                           outline=border_color, width=border_size)
            
            # Convert back to numpy array
            img_to_insert = np.array(pil_img)
            
        else:
            # For other cells, place images as usual
            img = io.imread(os.path.join(image_dir, image_files[img_index]))
            img = transform.resize(img, (cell_h - 2 * border_size, cell_w - 2 * border_size), 
                                 preserve_range=True).astype(np.uint8)
            # Add border but no rounded corners
            img = add_border(img, border_color, border_size, round_corners=False)
            
            # Ensure we handle RGBA images correctly
            if len(img.shape) > 2 and img.shape[2] == 4:  # RGBA image
                # Create RGB version by alpha blending with background
                alpha = img[:, :, 3:4] / 255.0
                rgb_img = np.full((*img.shape[:2], 3), bg_color, dtype=np.uint8)
                for i in range(3):  # Blend each RGB channel
                    rgb_img[:, :, i] = (img[:, :, i] * alpha[:, :, 0] + 
                                      bg_color[i] * (1 - alpha[:, :, 0])).astype(np.uint8)
                img = rgb_img
            
            # Create properly sized image to insert
            h, w = img.shape[:2]
            img_to_insert = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            img_to_insert[:h, :w, :] = img[:, :, :3]  # Only take RGB channels
            
            img_index += 1
        
        collage[y:y + cell_h, x:x + cell_w] = img_to_insert

    io.imsave(output_path, collage)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# ========================
# ✅ Example Usage Section
# ========================

# 1. Standard Grid (2x2)
create_grid_collage(
    image_dir="images",
    output_path="collage_grid_2x2.jpg",
    rows=2, cols=2,
    spacing=10,
    output_size=(530, 600),  # 1000x600 as requested
    border_size=5,
    border_color=(0, 0, 0),
    bg_color=(240, 240, 240)
)

# 2. Designer Layout
create_designer_layout(
    image_dir="images",
    output_path="collage_designer.jpg",
    output_size=(530, 600),  # 1000x600 as requested
    spacing=10,
    border_size=5,
    border_color=(255, 165, 0),  # Orange
    bg_color=(255, 255, 255)
)

# 3. 3x3 with Center Text (only stylish text in center, no image)
create_3x3_with_center_text(
    image_dir="images",
    output_path="collage_3x3_text.jpg",
    output_size=(530, 600),
    spacing=10,
    border_size=5,
    border_color=(147, 112, 219),  # Medium Purple
    bg_color=(245, 245, 245),
    center_text="Santorini, Greece",
    font_path="arial.ttf"  # Using system font as fallback
)
