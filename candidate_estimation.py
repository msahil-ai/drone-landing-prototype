import cv2
import numpy as np

def calculate_top_landing_zones(blurred_risk_matrix, blended_output, num_candidates=3, border_padding=100, min_distance=150):
    """
    Calculates the safest landing coordinates and draws them on the blended output.
    """
    h, w = blurred_risk_matrix.shape
    
    # 1. Create binary mask (0 = wall/danger, 255 = safe)
    _, binary_safe_mask = cv2.threshold(blurred_risk_matrix, 50, 255, cv2.THRESH_BINARY_INV)

    # 2. Apply edge constraints (don't land on the absolute edge of the camera view)
    valid_search_area = np.zeros_like(binary_safe_mask)
    valid_search_area[border_padding:h-border_padding, border_padding:w-border_padding] = 255
    constrained_mask = cv2.bitwise_and(binary_safe_mask, valid_search_area)

    # 3. Apply Distance Transform
    dist_transform = cv2.distanceTransform(constrained_mask, cv2.DIST_L2, 5)

    candidates = []
    
    # 4. Search loop for Top Candidates
    for _ in range(num_candidates):
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist_transform)
        if max_val > 0:
            candidates.append(max_loc)
            # Wipe out this peak so the next loop finds the *next* best spot
            cv2.circle(dist_transform, max_loc, min_distance, 0, -1)

    # 5. Visual Marker Rendering
    colors = [(0, 255, 0), (255, 0, 0), (0, 255, 255)] # Green, Blue, Yellow
    labels = ["LZ-1", "LZ-2", "LZ-3"]
    final_output = blended_output.copy()

    for i, (x, y) in enumerate(candidates):
        cv2.circle(final_output, (x, y), 30, colors[i], 3)
        cv2.circle(final_output, (x, y), 5, colors[i], -1)
        cv2.putText(final_output, labels[i], (x - 20, y - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[i], 2)

    return final_output, candidates