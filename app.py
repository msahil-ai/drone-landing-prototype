import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

# Import our custom modular logic
from heatmap import generate_risk_heatmap
from candidate_estimation import calculate_top_landing_zones
from depth_estimation import get_depth_risk_map # NEW: Import the depth layer

st.set_page_config(page_title="UAV Landing Engine", layout="wide")
st.title("Edge-Vision UAV Landing Zone Recommender")

# Cache the heavy YOLO model
@st.cache_resource
def load_model():
    return YOLO("best.pt") #best.pt is a custom-trained model on VisDrone dataset 25 epochs

model = load_model()

uploaded_file = st.file_uploader("Upload Drone Telemetry (Image)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the image
    image = Image.open(uploaded_file).convert('RGB') # Keep a clean PIL copy for the Depth Model
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR) # OpenCV copy for YOLO & Canny
    h, w, _ = img.shape
    
    st.write("### Processing Navigational Pipeline...")
    
    # 1. Run Semantic AI Inference (YOLO)
    results = model(img)
    
    # 2. Run Geometric Depth Estimation
    # We use a spinner because depth estimation takes a second to calculate
    with st.spinner("Calculating 3D surface geometry & slopes..."):
        depth_risk_map = get_depth_risk_map(image, target_shape=(h, w))
    
    # 3. Call Heatmap Module (Now fusses YOLO, Canny, AND Depth)
    # Notice we are passing the depth_risk_map into the function now
    blurred_risk_matrix, blended_output, obstacles = generate_risk_heatmap(img, results, depth_risk_map)
    
    # 4. Call Candidate Estimation Module
    final_output, candidates = calculate_top_landing_zones(blurred_risk_matrix, blended_output)
    
    # UI Display Formatting
    final_rgb = cv2.cvtColor(final_output, cv2.COLOR_BGR2RGB)
    original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Raw Sensor Input")
        # Forcing the modern layout parameter
        st.image(original_rgb, use_container_width=True) 
    with col2:
        st.subheader("Calculated Costmap & LZ Candidates")
        # Forcing the modern layout parameter
        st.image(final_rgb, use_container_width=True)
        
    st.success(f"**Telemetry Evaluated:** {obstacles} dynamic obstacles avoided. Found {len(candidates)} viable landing zones.")