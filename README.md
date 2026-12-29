# FaceTest — Real-Time Gesture Recognition

A Python computer vision project that detects faces and hand gestures in real time using OpenCV and MediaPipe, applying interactive augmented reality filters through a webcam. This project was developed primarily with AI assistance as part of my learning journey in Python and computer vision.

## Features

- Real-time face detection
- Two-hand tracking
- Hand landmark detection
- Custom gesture recognition
- Dynamic PNG face filters
- Automatic filter resizing
- Transparent image support

## Technologies

- Python
- OpenCV
- MediaPipe
- NumPy

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Press **Q** to close the application.

## How It Works

The application captures webcam frames, detects facial regions and hand landmarks, and applies custom image overlays according to predefined gestures.

All video processing is performed locally.

## Current Limitations

- Gesture recognition works best with upright hands.
- Filters are applied to the largest detected face.
- Head rotation tracking is not yet implemented.

## Author

Ryan Abreu — Software Engineering Student

Developed as a learning project exploring Python, computer vision and AI-assisted development.
