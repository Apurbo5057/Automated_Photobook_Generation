import os
import numpy as np
from skimage import io, transform
from matplotlib import pyplot as plt  # For optional display

def create_collage(
    image_dir="images",
    output_path="collage_scikit.jpg",
    rows=2,
    cols=2,  # Default changed to 2x2 grid (4 images)
    target_height=400,  # Target height for each image (width auto-adjusted)
    spacing=10,         # Space between images (pixels)
    bg_color=(255, 255, 255),  # White background (RGB)
    border_size=3,      # Border thickness in pixels
    border_color=(0, 0, 0),  # Border color (black)
    output_size=(1000, 600)  # Desired output size (width, height)
):
    """
    Creates a grid collage with preserved aspect ratios and spacing.
    Images are resized to fill the entire page with specified number of rows and columns.
    """
    # Load images
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        raise ValueError(f"No images found in {image_dir}!")
    
    # Limit to exactly the needed number of images
    needed_images = rows * cols
    if len(image_files) < needed_images:
        print(f"Warning: Only {len(image_files)} images found, but {needed_images} needed for {rows}x{cols} grid")
    
    # Sort image files for predictable order (optional)
    image_files.sort()
    selected_files = image_files[:needed_images]
    
    # Calculate individual cell dimensions
    total_width, total_height = output_size
    cell_width = (total_width - (cols - 1) * spacing) // cols
    cell_height = (total_height - (rows - 1) * spacing) // rows
    
    print(f"Creating {rows}x{cols} collage with cell size: {cell_width}x{cell_height}")
    
    images = []
    for img_file in selected_files:  # Use only exactly needed images
        img_path = os.path.join(image_dir, img_file)
        img = io.imread(img_path)
        
        # Resize to fill the cell entirely
        img_resized = transform.resize(img, (cell_height, cell_width), 
                                     preserve_range=True, 
                                     mode='constant').astype(np.uint8)
        images.append(img_resized)
        
        # Print shape info for debugging
        print(f"Image {img_file}: resized to {img_resized.shape}")
    
    # Create collage with the exact output dimensions
    collage_width, collage_height = output_size
    
    # Create blank canvas with exact dimensions
    collage = np.full((collage_height, collage_width, 3), bg_color, dtype=np.uint8)
    
    # Paste images into grid with uniform spacing and sizing
    y_pos = 0
    for i in range(rows):
        row_images = images[i*cols : (i+1)*cols]
        x_pos = 0
        
        for img in row_images:
            h, w = img.shape[:2]
            # Create a copy with border
            if border_size > 0:
                # Draw border on all sides
                border_img = img.copy()
                # Handle both RGB and RGBA images for border
                if len(img.shape) > 2 and img.shape[2] == 4:  # RGBA image
                    # For RGBA, we need to expand the color to match dimensions
                    # Create border color with alpha channel
                    border_color_with_alpha = np.array([*border_color, 255], dtype=np.uint8)
                    # Apply border to each side
                    for i in range(border_size):
                        border_img[i, :, :] = border_color_with_alpha  # Top
                        border_img[-i-1, :, :] = border_color_with_alpha  # Bottom
                        border_img[:, i, :] = border_color_with_alpha  # Left
                        border_img[:, -i-1, :] = border_color_with_alpha  # Right
                else:  # RGB image
                    border_color_array = np.array(border_color, dtype=np.uint8)
                    # Apply border to each side
                    for i in range(border_size):
                        border_img[i, :, :] = border_color_array  # Top
                        border_img[-i-1, :, :] = border_color_array  # Bottom
                        border_img[:, i, :] = border_color_array  # Left
                        border_img[:, -i-1, :] = border_color_array  # Right
                img = border_img
                
            # Handle both RGB and RGBA images by converting to RGB if needed
            if len(img.shape) > 2 and img.shape[2] == 4:  # RGBA image
                # Remove alpha channel or blend with background
                rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
                # Simple alpha blending with background color
                alpha = img[:,:,3:4] / 255.0
                rgb_img = (img[:,:,:3] * alpha + np.array(bg_color) * (1 - alpha)).astype(np.uint8)
                collage[y_pos:y_pos+h, x_pos:x_pos+w] = rgb_img
            else:  # RGB image
                collage[y_pos:y_pos+h, x_pos:x_pos+w] = img
            
            # Move to next position (fixed cell width)
            x_pos += cell_width + spacing
        
        # Move to next row (fixed cell height)
        y_pos += cell_height + spacing
    
    # Save and optionally display
    io.imsave(output_path, collage)
    print(f"Collage saved to {output_path}")
    
    # Display (requires matplotlib)
    plt.imshow(collage)
    plt.axis('off')
    plt.show()

# Example usage
create_collage(
    image_dir="images",                  # Folder with your images
    output_path="collage_4images.jpg",   # Output filename
    rows=2,                              # 2 rows
    cols=2,                              # 2 columns (total 4 images)
    spacing=10,                          # Small spacing between images
    bg_color=(240, 240, 240),            # Light gray background
    border_size=5,                       # 5 pixel border around each image
    border_color=(0, 0, 0),              # Black border color
    output_size=(530, 600)              # Output image size (width, height)
)