# Task 4: Object Detection and Tracking

Real-time object detection and tracking using **OpenCV**, **YOLO** and **SORT**.
Lightweight: only `opencv-python`, `numpy` and `scipy` are needed (no PyTorch).

## How it works
1. OpenCV reads frames from a webcam or a video file.
2. A pre-trained YOLOv4-tiny model (OpenCV DNN) detects objects in every frame.
   If the model cannot be downloaded, OpenCV's built-in pre-trained HOG people detector is used.
3. SORT (Kalman filter + Hungarian algorithm on IoU) gives each object a stable tracking ID.
4. Bounding boxes, labels and tracking IDs are drawn on every frame, shown in real time and saved.

## Files
- `main.py` : video input, detection, drawing, display, saving output
- `sort.py` : SORT tracker
- `main_ultralytics.py` : optional version using YOLOv8 (needs `pip install ultralytics`)
- `requirements.txt` : dependencies

## Run
```
pip install -r requirements.txt

python main.py --source 0                                   # webcam
python main.py --source video.mp4                           # video file
python main.py --source demo --no-show                      # sample video, no window
```
Press `q` to quit. The output is saved as `result.mp4`.
The YOLO model files (about 23 MB) are downloaded once into the `models` folder.
