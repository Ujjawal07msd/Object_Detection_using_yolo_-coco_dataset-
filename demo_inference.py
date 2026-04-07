import os
import cv2
from ultralytics import YOLO
import time

def run_all_in_one_demo():
    # 1. Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    model_path = os.path.join(project_root, 'model', 'yolov8n_best.pt')
    img_dir = os.path.join(project_root, 'dataset', 'coco8', 'images', 'train')

    # Clear screen for a clean presentation
    os.system('cls' if os.name == 'nt' else 'clear')

    print("================================================================")
    print("      DEEP LEARNING PROJECT: REAL-TIME OBJECT DETECTION         ")
    print("================================================================")
    print(f"Model: YOLOv8 Nano (Fine-tuned)")
    print(f"Dataset: COCO8 (8-class compact subset)")
    print("----------------------------------------------------------------")
    
    print("\n[STEP 1/3] Loading AI Model weights...")
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    model = YOLO(model_path)
    time.sleep(1)

    print("\n[STEP 2/3] Performing Inference on sample data...")
    if os.path.exists(img_dir):
        images = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
        if images:
            img_path = os.path.join(img_dir, images[0])
            results = model.predict(source=img_path, conf=0.25, verbose=False)
            
            # This plots the boxes and labels directly into a numpy array
            annotated_frame = results[0].plot()

            print("\n[STEP 3/3] SHOWING RESULTS ON SCREEN...")
            print("----------------------------------------------------------------")
            print("Detected Objects Summary:")
            for box in results[0].boxes:
                name = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                print(f" - Detected: {name} ({conf:.2f} confidence)")

            print("\n>>> LOOK AT THE POP-UP WINDOW TO SEE THE DETECTION <<<")
            print(">>> PRESS ANY KEY ON THE IMAGE WINDOW TO CLOSE IT <<<")

            # AUTOMATICALLY SHOW THE IMAGE
            cv2.imshow("Faculty Demo: YOLOv8 Object Detection", annotated_frame)
            
            # Keep window open until a key is pressed
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        else:
            print("Error: No images found.")
    else:
        print("Error: Dataset path not found.")

    print("\n================================================================")
    print("              PROJECT PRESENTATION COMPLETE                     ")
    print("================================================================")

if __name__ == "__main__":
    run_all_in_one_demo()
