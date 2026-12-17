"""Task 4: Object Detection and Tracking  (lightweight version)
Needs only: opencv-python, numpy, scipy   (no PyTorch / ultralytics)

Detector : YOLOv4-tiny (pre-trained, loaded with OpenCV DNN, downloaded once ~23 MB)
           -> if the download is not possible, it falls back to OpenCV's built-in
              pre-trained HOG people detector (no download needed)
Tracker  : SORT (sort.py)

Webcam            : python main.py --source 0
Video file        : python main.py --source video.mp4
Demo (downloads)  : python main.py --source demo
Add --no-show when there is no display window (phone / Colab / server).
"""
import argparse
import os
import time
import urllib.request

import cv2
import numpy as np

from sort import Sort

MODEL_DIR = "models"
FILES = {
    "yolov4-tiny.cfg": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
    "yolov4-tiny.weights": "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
    "coco.names": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names",
}
DEMO_URL = "https://ultralytics.com/images/bus.jpg"


def download(url, path, min_size=100):
    if os.path.exists(path) and os.path.getsize(path) >= min_size:
        return
    print(f"Downloading {os.path.basename(path)} ...")
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


class YoloDetector:
    """YOLOv4-tiny through OpenCV DNN (CPU)."""

    def __init__(self, conf=0.4, nms=0.4):
        os.makedirs(MODEL_DIR, exist_ok=True)
        paths = {n: os.path.join(MODEL_DIR, n) for n in FILES}
        for name, url in FILES.items():
            download(url, paths[name], min_size=5_000_000 if name.endswith(".weights") else 100)
        self.names = open(paths["coco.names"]).read().strip().split("\n")
        net = cv2.dnn_DetectionModel(paths["yolov4-tiny.cfg"], paths["yolov4-tiny.weights"])
        net.setInputParams(size=(416, 416), scale=1 / 255.0, swapRB=True)
        self.net, self.conf, self.nms = net, conf, nms

    def detect(self, frame):
        classes, scores, boxes = self.net.detect(frame, self.conf, self.nms)
        out = []
        if len(boxes):
            for c, s, (x, y, w, h) in zip(np.array(classes).flatten(), np.array(scores).flatten(), boxes):
                out.append([x, y, x + w, y + h, float(s), int(c)])
        return out


class HogDetector:
    """OpenCV's built-in pre-trained people detector (fallback, no download)."""
    names = ["person"]

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        scale = 640.0 / frame.shape[1] if frame.shape[1] > 640 else 1.0
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, w, h), s in zip(rects, np.array(weights).flatten()):
            if s > 0.5:
                out.append([x / scale, y / scale, (x + w) / scale, (y + h) / scale, float(s), 0])
        return out


def build_detector(kind, conf):
    if kind in ("yolo", "auto"):
        try:
            d = YoloDetector(conf)
            print("Detector: YOLOv4-tiny")
            return d
        except Exception as e:
            if kind == "yolo":
                raise SystemExit(f"Could not load YOLO: {e}")
            print(f"YOLO not available ({e}).\nUsing the built-in HOG people detector instead.")
    print("Detector: HOG people detector")
    return HogDetector()


def color_for(track_id):
    rng = np.random.RandomState(int(track_id) * 7)
    return tuple(int(c) for c in rng.randint(60, 255, 3))


def make_demo_video(out_path="demo_input.mp4", frames=120, size=(640, 480)):
    """Downloads a sample photo and pans over it to make a short test video."""
    img_path = "demo_image.jpg"
    download(DEMO_URL, img_path, min_size=1000)
    img = cv2.imread(img_path)
    h = img.shape[0]
    img = cv2.resize(img, None, fx=size[1] / h * 1.3, fy=size[1] / h * 1.3)
    h, w = img.shape[:2]
    wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for i in range(frames):
        x = int((w - size[0]) * i / (frames - 1))
        y = int((h - size[1]) * 0.5)
        wr.write(img[y:y + size[1], x:x + size[0]])
    wr.release()
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 = webcam, video file path, or 'demo'")
    ap.add_argument("--detector", default="auto", choices=["auto", "yolo", "hog"])
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--output", default="result.mp4")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    # 1. Video input
    if args.source == "demo":
        args.source = make_demo_video()
    source = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not fps_in or fps_in != fps_in or fps_in > 120:
        fps_in = 25
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)) if args.output else None

    # 2. Pre-trained detector + tracker
    detector = build_detector(args.detector, args.conf)
    tracker = Sort(max_age=20, min_hits=2, iou_threshold=0.3)

    show, prev, frame_no, seen = not args.no_show, time.time(), 0, set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1

        dets = detector.detect(frame)                 # 3. detect
        tracks = tracker.update(np.array(dets))       # 4. track (SORT)

        for x1, y1, x2, y2, tid, cls in tracks:       # 5. draw boxes + labels + IDs
            seen.add(int(tid))
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            color = color_for(tid)
            label = f"{detector.names[int(cls)]} ID:{int(tid)}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            top = max(y1 - th - 8, 0)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
            cv2.putText(frame, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        now = time.time()
        fps, prev = 1.0 / max(now - prev, 1e-6), now
        cv2.putText(frame, f"FPS: {fps:.1f}  Objects: {len(tracks)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if writer:
            writer.write(frame)
        if show:
            try:
                cv2.imshow("Object Detection and Tracking (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                show = False
                print("No display found, running without a window.")
        if frame_no % 20 == 0:
            print(f"Processed {frame_no}/{total or '?'} frames, {len(seen)} unique objects so far")

    cap.release()
    if writer:
        writer.release()
        print(f"Done. {frame_no} frames, {len(seen)} unique tracking IDs.")
        print(f"Result video saved to: {os.path.abspath(args.output)}")
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
