"""SORT (Simple Online and Realtime Tracking) - Kalman filter + Hungarian matching.
Written with numpy + scipy only (no filterpy needed)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(a, b):
    """IoU between every box in a (N,4) and every box in b (M,4). Boxes are x1,y1,x2,y2."""
    a = np.expand_dims(a, 1)
    b = np.expand_dims(b, 0)
    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def bbox_to_z(bbox):
    """x1,y1,x2,y2 -> centre x, centre y, area, aspect ratio."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    return np.array([bbox[0] + w / 2.0, bbox[1] + h / 2.0, w * h, w / float(h + 1e-9)]).reshape(4, 1)


def x_to_bbox(x):
    w = np.sqrt(max(x[2, 0] * x[3, 0], 0))
    h = x[2, 0] / (w + 1e-9)
    return np.array([x[0, 0] - w / 2.0, x[1, 0] - h / 2.0, x[0, 0] + w / 2.0, x[1, 0] + h / 2.0])


class KalmanBoxTracker:
    """One tracked object. State = [cx, cy, area, ratio, vx, vy, v_area]."""
    count = 0

    def __init__(self, bbox, cls):
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.eye(4, 7)
        self.R = np.diag([1.0, 1.0, 10.0, 10.0])
        self.P = np.eye(7)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.x = np.zeros((7, 1))
        self.x[:4] = bbox_to_z(bbox)

        self.cls = int(cls)
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1

    def predict(self):
        if self.x[6, 0] + self.x[2, 0] <= 0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return x_to_bbox(self.x)

    def update(self, bbox, cls):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.cls = int(cls)
        y = bbox_to_z(bbox) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def get_state(self):
        return x_to_bbox(self.x)


class Sort:
    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age            # frames to keep a lost track
        self.min_hits = min_hits          # detections needed before showing an ID
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets):
        """dets: array (N,6) -> x1,y1,x2,y2,score,class.
        Returns array (M,6) -> x1,y1,x2,y2,track_id,class."""
        self.frame_count += 1
        dets = np.empty((0, 6)) if dets is None or len(dets) == 0 else np.asarray(dets, dtype=float)

        # 1. predict new positions of existing tracks
        preds = []
        for t in list(self.trackers):
            p = t.predict()
            if np.any(np.isnan(p)):
                self.trackers.remove(t)
            else:
                preds.append(p)
        preds = np.array(preds).reshape(-1, 4)

        # 2. match detections to tracks (IoU + Hungarian algorithm)
        matched, unmatched_dets = [], list(range(len(dets)))
        if len(preds) and len(dets):
            iou = iou_batch(dets[:, :4], preds)
            rows, cols = linear_sum_assignment(-iou)
            unmatched_dets = [d for d in range(len(dets)) if d not in rows]
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.iou_threshold:
                    matched.append((r, c))
                else:
                    unmatched_dets.append(r)

        # 3. update matched tracks, create new tracks for unmatched detections
        for d, t in matched:
            self.trackers[t].update(dets[d, :4], dets[d, 5])
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[d, :4], dets[d, 5]))

        # 4. collect output and delete dead tracks
        out = []
        for t in self.trackers:
            if t.time_since_update < 1 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                out.append(np.concatenate([t.get_state(), [t.id, t.cls]]))
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return np.array(out) if out else np.empty((0, 6))
