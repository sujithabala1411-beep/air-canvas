# Air Canvas ✋🎨

A hand-tracking based virtual drawing application built using Computer Vision. Draw on screen using just your index finger — no mouse, no touch, just air!

## Output
![Air Canvas Output](output.png)

## Features

- ✋ Real-time hand tracking using MediaPipe
- ☝️ Draw mode — raise your index finger to draw
- ✌️ Selection mode — raise index + middle finger to pick a color or tool
- 🎨 Multiple colors — Blue, Green, Red, Yellow
- 🧹 Eraser tool
- 🗑️ Clear canvas button

## Tech Stack

- Python
- OpenCV
- MediaPipe
- NumPy

## Setup & Run

```bash
python -m venv venv
venv\Scripts\activate      # Windows
pip install opencv-python==4.10.0.84 mediapipe==0.10.14 numpy
python air_canvas.py
```

Press **q** to quit.

## Controls

| Gesture | Action |
|---|---|
| ☝️ Index finger up | Draw |
| ✌️ Index + Middle up | Select color / eraser / clear |

## Author

Sujitha B 
