import cv2
import numpy as np
import torch
from transformers import pipeline

# Load the lightweight version of Depth Anything
depth_estimator = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")

def get_depth_risk_map(img_pil, target_shape):
    """
    Returns a normalized depth gradient map. Sharp changes in depth (slopes/drop-offs) become danger zones.
    """
    # 1. Run inference (requires a PIL Image)
    depth_output = depth_estimator(img_pil)
    depth_image = np.array(depth_output["depth"])
    
    # 2. Resize to match our master Costmap
    h, w = target_shape
    depth_resized = cv2.resize(depth_image, (w, h))
    
    # 3. Calculate Depth Gradients (The Slope)
    # A flat surface has a gradient of 0. A steep cliff has a massive gradient.
    sobelx = cv2.Sobel(depth_resized, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(depth_resized, cv2.CV_64F, 0, 1, ksize=5)
    slope_magnitude = cv2.magnitude(sobelx, sobely)
    
    # Normalize the slope to a 0-255 risk scale
    cv2.normalize(slope_magnitude, slope_magnitude, 0, 255, cv2.NORM_MINMAX)
    
    return slope_magnitude.astype(np.uint8)