"""
Land cover segmentation using DeepLabV3+.
Classifies each pixel into: vegetation, built surface, bare ground, water.
"""
import os
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torchvision.transforms as T
from PIL import Image
from src.config import DATA_PROCESSED, MODELS_DIR

# Class mapping for our use case
CLASSES = {
    0: "background",
    1: "vegetation",    # Trees, grass, shrubs
    2: "built_surface", # Buildings, roads, concrete
    3: "bare_ground",   # Exposed soil
    4: "water",         # Rivers, lakes
}

def load_deeplabv3():
    """Load pretrained DeepLabV3+ model."""
    print("Loading DeepLabV3+ (pretrained on COCO)...")
    
    # Create models directory if it doesn't exist
    os.makedirs(MODELS_DIR, exist_ok=True)
    # Configure Torch Hub config directory so it caches appropriately
    torch.hub.set_dir(MODELS_DIR)

    model = torch.hub.load(
        'pytorch/vision:v0.15.0',
        'deeplabv3_resnet101',
        pretrained=True
    )
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on: {device}")

    return model, device


def create_rgb_image(processed_dir):
    """
    Create an RGB image from preprocessed Sentinel-2 bands.
    Returns numpy array (H, W, 3) normalized to 0-255.
    """
    red_path = os.path.join(processed_dir, "sentinel2_red.tif")
    green_path = os.path.join(processed_dir, "sentinel2_green.tif")
    blue_path = os.path.join(processed_dir, "sentinel2_blue.tif")

    with rasterio.open(red_path) as src:
        red = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    with rasterio.open(green_path) as src:
        green = src.read(1).astype(np.float32)

    with rasterio.open(blue_path) as src:
        blue = src.read(1).astype(np.float32)

    # Stack to RGB
    rgb = np.stack([red, green, blue], axis=-1)

    # Normalize to 0-255 (Sentinel-2 L2A values are typically 0-10000)
    for i in range(3):
        band = rgb[:, :, i]
        valid = band[band > 0]
        if len(valid) > 0:
            p2, p98 = np.percentile(valid, [2, 98])
            rgb[:, :, i] = np.clip((band - p2) / (p98 - p2) * 255, 0, 255)

    rgb = rgb.astype(np.uint8)

    # Save RGB composite
    rgb_path = os.path.join(processed_dir, "rgb_composite.tif")
    rgb_profile = profile.copy()
    rgb_profile.update(count=3, dtype='uint8')
    with rasterio.open(rgb_path, "w", **rgb_profile) as dst:
        for i in range(3):
            dst.write(rgb[:, :, i], i + 1)

    print(f"RGB composite saved: {rgb_path} ({rgb.shape})")
    return rgb, profile


def segment_image(model, device, rgb_image, tile_size=512):
    """
    Run DeepLabV3+ segmentation on the RGB image.
    Uses tiling for large images to avoid memory issues.
    """
    h, w = rgb_image.shape[:2]
    segmentation = np.zeros((h, w), dtype=np.uint8)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"Segmenting image ({h}x{w}) in {tile_size}x{tile_size} tiles...")

    stride = tile_size - 64  # Overlap for edge effects
    total_tiles = ((h - 1) // stride + 1) * ((w - 1) // stride + 1)
    tile_count = 0

    with torch.no_grad():
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                tile_count += 1
                if tile_count % 50 == 0:
                    print(f"  Tile {tile_count}/{total_tiles}")

                # Extract tile
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                tile = rgb_image[y:y_end, x:x_end]

                # Pad if needed
                pad_h = tile_size - tile.shape[0]
                pad_w = tile_size - tile.shape[1]
                if pad_h > 0 or pad_w > 0:
                    tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

                # Run model
                input_tensor = transform(Image.fromarray(tile)).unsqueeze(0).to(device)
                output = model(input_tensor)['out'][0]
                pred = output.argmax(0).cpu().numpy()

                # Remove padding
                pred = pred[:y_end - y, :x_end - x]

                # Remap COCO classes to our 5 classes
                remapped = remap_coco_classes(pred)
                segmentation[y:y_end, x:x_end] = remapped

    return segmentation


def remap_coco_classes(coco_pred):
    """
    Remap COCO 21-class predictions to our 5 classes.
    """
    result = np.full_like(coco_pred, 2)  # Default: built_surface

    # Vegetation-related
    result[coco_pred == 16] = 1  # potted plant -> vegetation

    # Background (ambiguous - will be resolved by NDVI)
    result[coco_pred == 0] = 0  # background

    return result


def refine_with_ndvi(segmentation, ndvi_path):
    """
    Refine DeepLab segmentation using NDVI values.
    """
    with rasterio.open(ndvi_path) as src:
        ndvi = src.read(1)

    # Resize NDVI to match segmentation if needed
    if ndvi.shape != segmentation.shape:
        from skimage.transform import resize
        ndvi = resize(ndvi, segmentation.shape, preserve_range=True)

    refined = segmentation.copy()

    # High NDVI -> vegetation regardless of DeepLab
    refined[ndvi > 0.35] = 1  # vegetation

    # Medium NDVI + background -> grass/sparse vegetation
    refined[(ndvi > 0.15) & (ndvi <= 0.35) & (segmentation == 0)] = 1

    # Very low NDVI + background -> bare ground or built
    refined[(ndvi < 0.1) & (segmentation == 0)] = 2  # built surface

    # Negative NDVI -> water
    refined[ndvi < -0.1] = 4  # water

    return refined


def run_segmentation():
    """Full segmentation pipeline."""
    # 1. Load model
    model, device = load_deeplabv3()

    # 2. Create RGB composite
    rgb, profile = create_rgb_image(DATA_PROCESSED)

    # 3. Run DeepLab segmentation
    raw_seg = segment_image(model, device, rgb)

    # 4. Refine with NDVI
    ndvi_path = os.path.join(DATA_PROCESSED, "ndvi.tif")
    if os.path.exists(ndvi_path):
        print("Refining segmentation with NDVI...")
        final_seg = refine_with_ndvi(raw_seg, ndvi_path)
    else:
        print("WARNING: No NDVI found. Using raw DeepLab output.")
        final_seg = raw_seg

    # 5. Save segmentation mask
    output_path = os.path.join(DATA_PROCESSED, "segmentation.tif")
    seg_profile = profile.copy()
    seg_profile.update(dtype='uint8', count=1, nodata=255)
    with rasterio.open(output_path, "w", **seg_profile) as dst:
        dst.write(final_seg, 1)

    # 6. Print statistics
    total = final_seg.size
    for cls_id, cls_name in CLASSES.items():
        count = (final_seg == cls_id).sum()
        pct = count / total * 100
        print(f"  {cls_name}: {pct:.1f}%")

    print(f"\nSegmentation saved: {output_path}")
    return output_path


# FALLBACK: If DeepLabV3+ fails or is too slow, use pure NDVI-based segmentation
def run_ndvi_segmentation():
    """
    Simple threshold-based segmentation using only NDVI.
    Use this if DeepLabV3+ has issues.
    """
    ndvi_path = os.path.join(DATA_PROCESSED, "ndvi.tif")

    with rasterio.open(ndvi_path) as src:
        ndvi = src.read(1)
        profile = src.profile.copy()

    seg = np.zeros_like(ndvi, dtype=np.uint8)

    seg[ndvi < -0.1] = 4   # water
    seg[(ndvi >= -0.1) & (ndvi < 0.1)] = 2   # built surface
    seg[(ndvi >= 0.1) & (ndvi < 0.2)] = 3    # bare ground
    seg[(ndvi >= 0.2) & (ndvi < 0.4)] = 1    # sparse vegetation
    seg[ndvi >= 0.4] = 1                       # dense vegetation (trees)

    output_path = os.path.join(DATA_PROCESSED, "segmentation.tif")
    profile.update(dtype='uint8', count=1, nodata=255)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(seg, 1)

    total = seg.size
    for cls_id, cls_name in CLASSES.items():
        count = (seg == cls_id).sum()
        pct = count / total * 100
        print(f"  {cls_name}: {pct:.1f}%")

    print(f"\nNDVI-based segmentation saved: {output_path}")
    return output_path


if __name__ == "__main__":
    try:
        run_segmentation()
    except Exception as e:
        print(f"DeepLabV3+ failed: {e}")
        print("Falling back to NDVI-based segmentation...")
        run_ndvi_segmentation()
