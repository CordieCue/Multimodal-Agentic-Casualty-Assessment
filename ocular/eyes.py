"""Ocular alertness: are the casualty's eyes OPEN or CLOSED?  The eye_classifier models (gate_3_pipelline/
eye_classifier, the ResNet-18 + DeiT-Tiny ensemble), per-frame logic ported unchanged from its pipeline.py
(through the gate3 port, gate3/vision/ocular.py - pipeline.py parses its CLI at import and cannot be imported):

    InsightFace face + 5 keypoints (YOLOv8n fallback) -> face area gate -> rotation-aligned eye strip
    (upright head) or the top 60% of the face box (rolled head / no keypoints) -> 224x224 ->
    (resnet + deit) / 2 / T -> p(non-testable) x 0.5 -> abstain below 0.3 -> 0 closed / 1 open / 2 non-testable

Only the LARGEST face counts (the casualty at the stop), as in the gate3 port.  The face detector is InsightFace's
SCRFD (det_10g.onnx), run as FaceAnalysis(allowed_modules=["detection"]) runs it: the bbox and the 5 keypoints
come from it; the other buffalo_l models give nothing this logic uses.  Its code is vendored (scrfd.py), so the
insightface package is not needed; onnxruntime and timm come from ocular/pylibs/ when the image lacks them.
vote(): the run-level rule - since 2026-11-04 the user's: eyes open in < OPEN_MIN_PCT (30) % of the frames with a
face = CLOSED, else OPEN (it was eye_classifier/README.md section 5)."""
from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOSED_I, OPEN_I, NT_I = 0, 1, 2
LABELS = ["closed", "open", "non-testable"]
EYE_SCALE_W, EYE_SCALE_H = 2.2, 1.1      # eye strip size, x the inter-ocular distance (pipeline.py)
# teleops 2026-10-21: the face detector (SCRFD, CPU) took 340 ms per full 1080x1920 frame on an idle NX and 650-700 ms
# beside the audio task: ~1.4 frames/s. Once a face is found, the next frames are searched only in a region around it
# (ROI_SCALE x the face, the detector at ROI_INPUT: 49 ms, the same face within 7-16 px on the rover's frames); no
# face there -> the whole frame as before. 4 CPU threads beat 8 / the default (290 vs 320-340 ms).
MAX_EYE_ROLL, MIN_EYE_RATIO = 30.0, 0.22  # deg; inter-ocular / face width (pipeline.py)


def _path(p):
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else HERE / p


class EyeEngine:
    def __init__(self, cfg):
        import cv2
        import timm
        import torch
        from torchvision import models, transforms

        self.cv2, self.torch, self.cfg = cv2, torch, cfg
        self.min_area, self.max_area = int(cfg["min_area"]), int(cfg["max_area"])
        d = _path(cfg["weights_dir"])
        self.device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu"
                                   else "cpu")
        resnet = models.resnet18(weights=None)
        resnet.fc = torch.nn.Linear(resnet.fc.in_features, 3)
        resnet.load_state_dict(torch.load(d / "best_resnet.pth", map_location=self.device))
        deit = timm.create_model("deit_tiny_patch16_224", pretrained=False)
        deit.head = torch.nn.Linear(deit.head.in_features, 3)
        deit.load_state_dict(torch.load(d / "best_deit.pth", map_location=self.device))
        self.resnet, self.deit = resnet.to(self.device).eval(), deit.to(self.device).eval()
        self.temperature = float(torch.load(d / "calibration.pth", map_location=self.device)["temperature"])
        self.transform = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        try:                                             # InsightFace's SCRFD detector, vendored (scrfd.py)
            from .scrfd import SCRFD
        except ImportError:
            from scrfd import SCRFD
        root = _path(cfg["insightface_root"])            # <root>/models/buffalo_l/det_10g.onnx
        import onnxruntime                               # teleops: its own session - CPU threads, and quiet (the
        onnxruntime.set_default_logger_severity(3)       # model's fixed 640 shapes warn on every smaller input)
        so = onnxruntime.SessionOptions()
        so.intra_op_num_threads = int(cfg.get("det_threads", 4))
        so.log_severity_level = 3
        model = str(root / "models" / "buffalo_l" / "det_10g.onnx")
        self.det = SCRFD(model_file=model, session=onnxruntime.InferenceSession(
            model, so, providers=["CPUExecutionProvider"]))
        self.roi_scale = float(cfg.get("roi_scale", 3.0))          # teleops: the face region (see the top)
        self.roi_input = (int(cfg.get("roi_input", 256)),) * 2
        self.roi_max_age = float(cfg.get("roi_max_age_s", 1.5))
        self._last = None                                # (the last face's box, when) for the face region
        # = FaceAnalysis(allowed_modules=["detection"]).prepare(ctx_id, det_size): the same input size and threshold
        self.det.prepare(0 if self.device.type == "cuda" else -1, input_size=tuple(cfg.get("det_size", (640, 640))),
                         det_thresh=0.5)
        self.det_providers = self.det.session.get_providers()
        self.yolo = None
        y = d / "yolov8n.pt"
        if cfg.get("yolo_fallback", True) and y.exists():
            from ultralytics import YOLO
            self.yolo = YOLO(str(y))

    # --- ported from eye_classifier/pipeline.py --------------------------------------------------------
    def _predict(self, img):
        torch = self.torch
        t = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = (self.resnet(t) + self.deit(t)) / 2 / self.temperature
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        closed_p, open_p, nt_p = probs
        nt_p *= 0.5
        total = closed_p + open_p + nt_p
        closed_p, open_p = closed_p / total, open_p / total
        if max(open_p, closed_p) < 0.3:
            return NT_I
        return OPEN_I if open_p > closed_p else CLOSED_I

    @staticmethod
    def _reliable(le, re, face_w):
        d = float(np.hypot(re[0] - le[0], re[1] - le[1]))
        if d < 1 or face_w <= 0:
            return False
        roll = abs(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
        roll = min(roll, 180.0 - roll)
        return roll <= MAX_EYE_ROLL and d / float(face_w) >= MIN_EYE_RATIO

    def _aligned_crop(self, frame, le, re):
        cv2 = self.cv2
        cx, cy = (le[0] + re[0]) / 2.0, (le[1] + re[1]) / 2.0
        d = float(np.hypot(re[0] - le[0], re[1] - le[1]))
        if d < 1:
            return None
        angle = np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
        rot = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))
        w, h = max(int(d * EYE_SCALE_W), 16), max(int(d * EYE_SCALE_H), 8)
        x1, y1 = max(int(cx - w / 2), 0), max(int(cy - h / 2), 0)
        crop = rot[y1:y1 + h, x1:x1 + w]
        return crop if crop.size else None

    def _region(self, frame):
        """teleops: the face region around the last face (or None): (x1, y1) and the crop."""
        if self._last is None or time.monotonic() - self._last[1] > self.roi_max_age:
            return None
        x1, y1, x2, y2 = self._last[0]
        h, w = frame.shape[:2]
        cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, self.roi_scale * max(x2 - x1, y2 - y1)
        X1, Y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        X2, Y2 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
        if X2 - X1 < 32 or Y2 - Y1 < 32:
            return None
        return X1, Y1, np.ascontiguousarray(frame[Y1:Y2, X1:X2])

    def _faces(self, frame):
        mode = "insightface"
        bboxes = kpss = None
        roi = self._region(frame)
        if roi is not None:                              # teleops: the region around the last face first
            X1, Y1, crop = roi
            bboxes, kpss = self.det.detect(crop, input_size=self.roi_input, max_num=0, metric="default")
            if bboxes.shape[0]:
                bboxes[:, [0, 2]] += X1
                bboxes[:, [1, 3]] += Y1
                if kpss is not None:
                    kpss[:, :, 0] += X1
                    kpss[:, :, 1] += Y1
                mode = "insightface (face region)"
        if bboxes is None or not bboxes.shape[0]:        # the whole frame, as the eye_classifier does
            bboxes, kpss = self.det.detect(frame, max_num=0, metric="default")       # FaceAnalysis.get()
        if bboxes.shape[0]:
            k = int(np.argmax((bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])))
            self._last = (bboxes[k, 0:4].copy(), time.monotonic())
        else:
            self._last = None
        faces = []
        for i in range(bboxes.shape[0]):
            f = type("Face", (), {})()
            f.bbox, f.det_score = bboxes[i, 0:4], bboxes[i, 4]
            f.kps = kpss[i] if kpss is not None else None
            faces.append(f)
        if faces:
            return faces, mode
        if self.yolo is None:
            return [], "none"
        out = []
        for r in self.yolo(frame, verbose=False):
            for box in r.boxes:
                fake = type("Face", (), {})()
                fake.bbox = np.array(list(map(int, box.xyxy[0])))
                fake.kps = None
                out.append(fake)
        return out, ("yolo" if out else "none")

    def frame_label(self, frame):
        """-> (0 closed / 1 open / 2 non-testable, or None when no face was found;  info dict;  the 224x224
        crop the model saw, or None)."""
        t = time.perf_counter()                       # teleops: each model's time (the run's TIMINGS)
        faces, mode = self._faces(frame)
        det_ms = round(1000 * (time.perf_counter() - t), 1)
        if not faces:
            return None, dict(detector=mode, det_ms=det_ms), None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x1, y1, x2, y2 = np.asarray(face.bbox).astype(int)
        area = int((x2 - x1) * (y2 - y1))
        info = dict(detector=mode, area=area, box=[int(x1), int(y1), int(x2), int(y2)], det_ms=det_ms)
        if area < self.min_area or area > self.max_area:
            info["crop"] = "area gate"
            return NT_I, info, None
        crop = None
        kps = getattr(face, "kps", None)
        if kps is not None and self._reliable(kps[0], kps[1], x2 - x1):
            crop = self._aligned_crop(frame, kps[0], kps[1])
            info["crop"] = "eye strip"
        if crop is None:
            crop = frame[max(y1, 0):y1 + int(0.6 * (y2 - y1)), max(x1, 0):x2]
            info["crop"] = "top 60%"
        if crop is None or crop.size == 0:
            return None, info, None
        crop = self.cv2.resize(crop, (224, 224))
        t = time.perf_counter()
        label = self._predict(crop)
        info["cls_ms"] = round(1000 * (time.perf_counter() - t), 1)
        return label, info, crop


OPEN_MIN_PCT = 30   # teleops 2026-11-04 (the user): eyes open in fewer than this % of the frames with a face = CLOSED


def vote(preds, threshold=0.4):
    """The run's eyes from the per-frame labels (0 closed / 1 open / 2 non-testable, over every frame with a face).
    teleops 2026-11-04, the user's rule: open in < OPEN_MIN_PCT % of them -> CLOSED, else OPEN. NON-TESTABLE as
    before: no frame, or mostly unreadable (non-testable >= threshold) with as many open as closed (e.g. 100 %
    non-testable). Before (eye_classifier/README.md section 5): closed >= 40 % -> CLOSED first, then open >= 40 % ->
    OPEN - 53 % open / 47 % closed was CLOSED."""
    if not preds:
        return "NON-TESTABLE"
    c = Counter(preds)
    n = len(preds)
    if c[NT_I] / n >= threshold and c[OPEN_I] == c[CLOSED_I]:
        return "NON-TESTABLE"
    return "CLOSED" if 100 * c[OPEN_I] < OPEN_MIN_PCT * n else "OPEN"      # integers: exactly 30 % is OPEN


def alertness(decision):
    """The eye_classifier decision -> the triage ocular alertness: OPEN / CLOSED / NOT_TESTABLE.  A blinking
    casualty has the eyes open (README: 'a blinking subject is a live, responsive subject')."""
    if decision in ("OPEN", "OPEN (BLINKING)"):
        return "OPEN"
    if decision == "CLOSED":
        return "CLOSED"
    return "NOT_TESTABLE"                  # NON-TESTABLE, UNCERTAIN
