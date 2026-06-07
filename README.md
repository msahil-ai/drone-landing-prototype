
# 🚁 Vision-to-Decision: Autonomous Safe Landing Zone (SLZ) Engine

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![Ultralytics](https://img.shields.io/badge/YOLOv8-Edge%20AI-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8)
![Streamlit](https://img.shields.io/badge/Streamlit-UI%2FDashboard-FF4B4B)

## 📌 Problem Definition
Micro-UAVs operating in disaster response or emergency missions frequently face communication blackouts or critical battery depletion, requiring immediate autonomous landing. While standard edge-AI models detect semantic obstacles (cars, pedestrians), they fail to analyze structural terrain geometry (slopes, water, tree canopies). 

This project bridges the gap between raw computer vision and deterministic robotic autonomy by transforming 2-D monocular telemetry into a **fused geometric risk-gradient costmap**, enabling verifiable, autonomous Safe Landing Zone (SLZ) selection.

---

## 🧠 System Architecture

The pipeline is built on a 5-layer modular architecture that fuses semantic deep learning with geometric terrain analysis.

![Architecture Pipeline](image_3c232b.png)

### The 5-Layer Pipeline:
1. **Layer 1: Semantic Perception (YOLOv8n):** A highly optimized edge model fine-tuned on the VisDrone dataset to extract real-time bounding boxes of dynamic obstacles from top-down perspectives.
2. **Layer 2: Depth Estimation (Depth Anything V2):** Recovers approximate surface geometry and per-pixel distance maps from a single 2-D RGB image to detect steep slopes and edge drop-offs.
3. **Layer 3: Geometric Risk Costmap:** Fuses semantic tensors and depth maps into a 2-D risk matrix. It utilizes Canny edge-density filtering to penalize rough terrain (e.g., tree canopies, rubble) and applies Gaussian propagation to enforce physical safety buffers.
4. **Layer 4: SLZ Selection:** An OpenCV Distance Transform algorithm calculates the peak local minima within the safe zones, isolating and ranking the top three target coordinates.
5. **Operator Dashboard / HMI:** A Streamlit-based interface designed for pre-mission constraint configuration and post-mission decision auditing, ensuring human-in-the-loop explainability.

---

## 📊 Prototype Visualization & Dashboard

The current iteration features an explainable UI that overlays the calculated costmap and top candidate coordinates directly onto the raw sensor input. 

*Notice how the sensor fusion successfully identifies the smooth concrete plaza as a safe zone (Blue) while actively penalizing the unannotated tree canopies (Red/Yellow) due to the Canny texture analysis.*

![Streamlit Dashboard](Screenshot%202026-06-07%20235706.jpg)

---

## ⚙️ Installation & Usage

### Prerequisites
Ensure you have Python 3.9+ installed and a CUDA-enabled GPU for optimal depth-estimation performance.

### Setup
```bash
# Clone the repository
git clone [https://github.com/msahil-ai/drone-landing-prototype.git](https://github.com/msahil-ai/drone-landing-prototype.git)
cd drone-landing-prototype

# Install required dependencies
pip install -r requirements.txt

```

### Running the Operator Dashboard

Deploy the Streamlit HMI locally to test the sensor fusion pipeline against raw telemetry images.

```bash
streamlit run app.py

```

---

## 🚀 Future Scope: Hardware Integration (ROS 2)

The immediate next phase of this project involves translating this validated Python logic into a physical deployment stack:

* **ROS 2 Node Encapsulation:** Wrapping the pipeline into a ROS 2 Humble node that subscribes to a down-facing camera topic.
* **Flight Controller Bridge:** Publishing the optimal SLZ coordinate as a `MapsToPose` action message to a PX4 Autopilot flight stack via the **Micro XRCE-DDS** bridge.
* **Fail-Safe Autonomy:** Enabling the edge-computer to bypass the UI and execute deterministic descent during simulated communication blackouts.

---

*Developed for research into Intelligent Software Systems and Human-AI Robotic Collaboration.*

```

```
