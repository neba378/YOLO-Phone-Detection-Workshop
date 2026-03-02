# Build, Compare, and Deploy Your Own Object Detector: "Productivity Enforcer"

## Project Overview
This repository contains the final deliverables for the YOLOv8 Object Detection Workshop. For this project, I trained three YOLOv8 models (Nano, Small, and Medium) on a custom dataset to detect mobile phones. 

For the real-time deployment (Part 6), I went beyond drawing bounding boxes and built a **"Productivity Enforcer."** This script uses time-delta logic to track how long a user is holding their phone on camera. If the distraction exceeds 4 seconds, the script triggers a flashing red warning screen.

**Dataset:** Mobile Phone Detection (1,523 images from Roboflow Universe)

---

## Repository Contents
* `Training_Notebook.ipynb`: The Google Colab notebook demonstrating dataset loading, training of the 3 models, and validation logs.
* `study_enforcer.py`: The custom Python script for real-time local webcam inference and time-based alarm logic.
* `best.pt`: The exported weights for the best-performing model (YOLOv8 Nano).
* `README.md`: Project documentation, analysis, and reproduction instructions.
* `screenshot.png`: Screenshot of the real-time detection output showing the custom logic.

---

## Part 2 & 3: Model Comparison Table
*Note: All models were trained for 20 epochs using an image size of 640. Inference speed was tested on a Tesla T4 GPU.*

| Model   | mAP50 | mAP50-95 | Precision | Recall | Speed (ms) | Size (MB) |
|---------|-------|----------|-----------|--------|------------|-----------|
| YOLOv8n | **0.845** | **0.498** | 0.850 | **0.751** | **2.4** | **6.2** |
| YOLOv8s | 0.824 | 0.464 | **0.888** | 0.679 | 5.1 | 22.5 |
| YOLOv8m | 0.772 | 0.431 | 0.841 | 0.674 | 12.2 | 52.0 |

---

## Part 4: Analyze Results

* **Which model achieved the highest accuracy?** 
Surprisingly, **YOLOv8n (Nano)** achieved the highest overall accuracy (mAP50 of 0.845) and the highest recall. 
* **Which model was the fastest?** 
**YOLOv8n** was the fastest, taking only 2.4ms for inference per image.
* **Which model is most suitable for real-time applications?** 
**YOLOv8n**. It is incredibly lightweight (6.2 MB), has the fastest inference speed, and actually provided the best accuracy for this specific training run. It easily runs on a standard CPU without causing video lag.
* **Is a larger model always better?** 
**No, and my results prove it.** The massive YOLOv8m (Medium) model performed the worst overall. Because we only trained for 20 epochs, the Medium model (with ~25 million parameters) did not have enough time to converge. The Nano model (with ~3 million parameters) learned the dataset much faster. Larger models require significantly more data and training epochs to outperform smaller models.

---

## Part 5: Metrics Analysis

* **Precision vs. Recall:** 
  * *Precision* measures false positives: Out of all the objects my model *claimed* were phones, how many were *actually* phones? YOLOv8s won here with 88.8%. 
  * *Recall* measures missed detections: Out of all the *actual* phones in the validation images, how many did the model successfully find? YOLOv8n won here with 75.1%.
* **Why one model performed better:** 
As noted, YOLOv8n performed the best overall because smaller neural networks converge much faster on smaller datasets (~1,500 images) over shorter training periods (20 epochs). 
* **Trade-offs between speed and accuracy:** 
Typically, there is a strict trade-off: using a heavier model (like Medium) will eventually increase accuracy but dramatically slows down inference speed (from 2.4ms up to 12.2ms in my tests). In real-world edge devices, this slowdown causes severe frame-rate drops.

---

## Part 6: Real-Time Deployment & Inference Results

To demonstrate real-world usability, I deployed the YOLOv8 Nano model to my local machine. The custom `study_enforcer.py` script tracks the duration the `phone` class is visible. 

### Inference Demo
**Demo Video Link:**[https://youtu.be/69Gt2mvXVf8]

**Detection Screenshot:**  
![Inference Screenshot](screenshot.png) 

### How to Reproduce Local Results (Linux/Ubuntu)
1. Clone this repository to your local machine.
2. Ensure you have Python installed, then create and activate a virtual environment to avoid OS package conflicts:
   ```bash
   python3 -m venv venv
   source venv/bin/activate