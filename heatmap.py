import cv2
import numpy as np

def generate_risk_heatmap(img, results, depth_risk_map, buffer=40, blur_kernel=(101, 101)):
    """
    Fuses YOLO semantic detection with Canny geometric texture analysis.
    Returns a unified master risk matrix and blended visual heatmap.
    """
    h, w = img.shape[:2]
    
    # ---------------------------------------------------------
    # LAYER 1: SEMANTIC PERCEPTION (YOLO DYNAMIC OBSTACLES)
    # ---------------------------------------------------------
    yolo_risk_matrix = np.zeros((h, w), dtype=np.uint8)
    obstacles_detected = 0

    for result in results:
        boxes = result.boxes
        for box in boxes:
            coords = box.xyxy[0].cpu().numpy().astype(int)
            xmin, ymin, xmax, ymax = coords
            confidence = float(box.conf[0].cpu().numpy())
            
            if confidence > 0.25:
                obstacles_detected += 1
                
                # Add physical safety buffer
                safe_ymin = max(0, ymin - buffer)
                safe_ymax = min(h, ymax + buffer)
                safe_xmin = max(0, xmin - buffer)
                safe_xmax = min(w, xmax + buffer)
                
                # Inject maximum risk (255)
                yolo_risk_matrix[safe_ymin:safe_ymax, safe_xmin:safe_xmax] = 255

    # ---------------------------------------------------------
    # LAYER 2: GEOMETRIC TEXTURE (CANNY EDGE DENSITY)
    # ---------------------------------------------------------
    # 1. Convert to grayscale (No imread needed, img is already an array)
    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Extract sharp edges (trees, rubble, power lines)
    edges = cv2.Canny(gray_image, 100, 200)
    
    # 3. Dilate the edges: Thicken the 1px lines into solid avoidance blocks
    dilation_kernel = np.ones((15, 15), np.uint8)
    thick_edges = cv2.dilate(edges, dilation_kernel, iterations=1)
    
    # 4. Blur the texture risk map to create a gradient
    edge_risk_map = cv2.GaussianBlur(thick_edges, (51, 51), 0)


    # ---------------------------------------------------------
    # LAYER 3: SENSOR FUSION (COMBINING BOTH LAYERS)
    # ---------------------------------------------------------
    # Blur the YOLO matrix to match gradients
    blurred_yolo_matrix = cv2.GaussianBlur(yolo_risk_matrix, blur_kernel, 0)
    # Master Fusion Weights: 50% YOLO, 30% Canny Texture, 20% Depth Slope
    w_yolo = 0.5
    w_edge = 0.3
    w_depth = 0.2
    
    # # fuse YOLO and Canny
    master_risk_matrix = cv2.addWeighted(blurred_yolo_matrix, w_yolo, edge_risk_map, w_edge, 0)
    # # fuse the result with the Depth map
    master_risk_matrix = cv2.addWeighted(master_risk_matrix, 1.0, depth_risk_map, w_depth, 0)

    # ---------------------------------------------------------
    # FINAL RENDER: VISUAL DASHBOARD OUTPUT
    # ---------------------------------------------------------
    # Generate the visual color map from the fused master matrix
    heatmap = cv2.applyColorMap(master_risk_matrix, cv2.COLORMAP_JET)
    
    # Blend it over the original drone frame
    blended_output = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    # We return the master_risk_matrix so candidate_estimation.py uses BOTH datasets to find the LZ
    return master_risk_matrix, blended_output, obstacles_detected