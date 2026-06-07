import cv2
from ultralytics import YOLO

# 1. Pre-trained YOLOv8 Nano model load karo (Yeh automatically internet se download ho jayega)
print("Loading model weights...")
model = YOLO("best.pt") 

# 2. Apne valset ke images folder se kisi bhi ek image ka path yahan dalo
image_path = r"C:\Users\mdsah\Desktop\drone_landing\images\0000001_02999_d_0000005.jpg"

# 3. Inference run karo
results = model(image_path)

# 4. Output ko display karo check karne ke liye
for result in results:
    im_array = result.plot()  # Bounding boxes draw karega
    cv2.imshow("YOLOv8 Drone View Test", im_array)
    cv2.waitKey(0)  # Koi bhi key press karne par window close hogi
    cv2.destroyAllWindows()