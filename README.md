# YOLOv8 Object Detection Project

![Deep Learning](https://img.shields.io/badge/Domain-Deep%20Learning-red)
![YOLOv8](https://img.shields.io/badge/Architecture-YOLOv8-blue)
![Python](https://img.shields.io/badge/Language-Python-yellow)

## 📌 Project Overview
This project implements a state-of-the-art Object Detection system using the **YOLOv8 (You Only Look Once)** architecture. It is designed to detect multiple object classes with high precision and real-time inference speeds. The model was fine-tuned on the **COCO8 dataset**, a subset of the industry-standard COCO dataset.

## 🚀 Features
*   **Real-time Inference:** Optimized for fast detection on CPU/GPU.
*   **All-in-One Demo:** A single script to visualize detections automatically.
*   **Pre-trained Weights:** Includes fine-tuned `.pt` weights for immediate use.
*   **Decoupled Head Architecture:** Separates classification and bounding box regression for better accuracy.

## 🏗️ Model Architecture
The project utilizes the **YOLOv8 Nano (yolov8n)** variant:
1.  **Backbone:** CSPDarknet53 for efficient feature extraction.
2.  **Neck:** PAN-FPN for multi-scale feature fusion.
3.  **Head:** Decoupled Head for anchor-free detection.

## 📁 Project Structure
```text
├── code/
│   └── demo_inference.py    # Main presentation/demo script
├── dataset/
│   └── coco8/               # Image and Label data
├── model/
│   └── yolov8n_best.pt      # Fine-tuned model weights
├── Deep Learning Task Report.docx  # Detailed Technical Report
├── requirements.txt         # Project Dependencies
└── README.md                # Project Documentation
```

## 🛠️ Installation & Usage
1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOLOv8-Object-Detection-COCO8.git
   cd YOLOv8-Object-Detection-COCO8
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Demo:**
   ```bash
   python code/demo_inference.py
   ```

## 📊 Results
*   **mAP@50:** 0.889
*   **mAP@50-95:** 0.655
*   **Classes Detected:** Person, Dog, Horse, Elephant, Umbrella, Potted Plant, etc.

## 🎓 Author
Developed as part of the Deep Learning Challenging Task 1.
