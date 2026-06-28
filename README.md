# 🔥💨 Fire and Smoke Detection Inference

A robust computer vision project for real-time fire and smoke detection, designed as an early warning system for safety and disaster prevention.

## 🚀 Overview

This repository contains the inference code for a high-performance **YOLOv8m** model trained from scratch to accurately detect fire and smoke in various environments. The model has been meticulously fine-tuned to handle challenging backgrounds and minimize false positives.

## 📊 Model Performance & Dataset

Achieving high accuracy in fire and smoke detection is notoriously difficult due to confusing background elements (like white skies, clouds, etc.). Here is how we tackled this:

- **Model Architecture**: YOLOv8m
- **Dataset Size**: 56,000+ manually annotated images.
- **Annotation Tool**: CVAT
- **Performance Metric**: **80% mAP (Mean Average Precision)**

### 🧠 Training Insights & Fine-tuning

The model went through rigorous training iterations (trained over 10 times) to refine its accuracy:
- **Class Balance**: Maintained a strict **1:1 ratio** between Fire and Smoke instances. Ensuring an equal dataset for both classes was crucial for maximizing the overall mAP.
- **Negative Mining for False Positives**: Initially, the model falsely detected backgrounds like white skies as smoke. To combat this, **10% of the dataset was injected with negative images** (images containing no fire/smoke but featuring challenging backgrounds). This forced the model to learn what *isn't* smoke, drastically reducing false positive detections.

## 🛠️ Technologies Used
- **Computer Vision**: OpenCV, YOLOv8
- **Machine Learning**: Deep Learning, Object Detection
- **Language**: Python

## 💡 Key Features
- High-accuracy real-time inference.
- Extremely robust against challenging background noise.
- Optimized for early disaster prevention systems.

## 🤝 Let's Connect
Feel free to reach out or contribute to this project!

*Tags: #ComputerVision #YOLOv8 #MachineLearning #DeepLearning #ArtificialIntelligence #FireDetection #SmokeDetection #DataAnnotation #AI #ObjectDetection #Python #DataScience*
