from ultralytics import YOLO
import cv2
from pathlib import Path
from datetime import datetime, timedelta
import csv
import platform

# ====== CONFIG ======
MODEL_PATH = "best.pt"
CAMERA_INDEX = 0
CONF_THRESH = 0.5
WINDOW_NAME = "Mask Detection"
ALERT_COOLDOWN_SEC = 2
CSV_PATH = Path("detections_log.csv")
TRACKER_CFG = "bytetrack.yaml"  # uses Ultralytics' bundled ByteTrack
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ====== AUDIO ======
IS_WINDOWS = platform.system().lower().startswith("win")
def beep():
    if IS_WINDOWS:
        import winsound
        winsound.Beep(900, 180)
    else:
        print("\a", end="")

# ====== LABEL MAP ======
def classify_label(raw_name: str) -> str | None:
    n = raw_name.lower().replace(" ", "").replace("-", "").replace("/", "")
    if "mask" not in n:
        return None
    if "no" in n or "without" in n or "incorrect" in n or "improper" in n or "wrong" in n:
        return "without_mask"
    return "with_mask"

# ====== CSV ======
def init_csv(path: Path):
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestamp", "event", "track_id", "type", "confidence", "x1", "y1", "x2", "y2"])

def log_detection(path: Path, event: str, track_id: int, det_type: str, conf: float, xyxy):
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(timespec="seconds"),
            event,
            int(track_id),
            det_type,
            round(float(conf), 4),
            int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
        ])

def draw_compliance_bar(img, compliance: float, origin=(12, 70), width=280, height=18):
    x, y = origin
    cv2.rectangle(img, (x, y), (x+width, y+height), (255, 255, 255), 2)
    fill_w = int(width * max(0.0, min(1.0, compliance)))
    cv2.rectangle(img, (x, y), (x+fill_w, y+height), (0, 255, 0), -1)
    cv2.putText(img, f"Compliance: {int(compliance*100)}%", (x, y-8),
                FONT, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

# ====== SETUP ======
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(CAMERA_INDEX)
init_csv(CSV_PATH)

# Track state per unique person
last_status_by_id = {}   # track_id -> "with_mask"/"without_mask"
unique_with = set()      # unique IDs ever seen with mask
unique_without = set()   # unique IDs ever seen without mask
last_beep_time = datetime.min

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Tracking-based inference (keeps IDs stable across frames)
    # NOTE: persist=True is crucial so YOLO keeps track state between calls
    results = model.track(
        source=frame,
        conf=CONF_THRESH,
        tracker=TRACKER_CFG,
        persist=True,
        verbose=False
    )

    r = results[0]
    annotated = r.plot()  # draw tracked boxes/labels/ids

    names = r.names
    boxes = r.boxes

    # Per-frame display counts (not totals) for UI only
    frame_with = 0
    frame_without = 0
    no_mask_event_happened = False

    if boxes is not None and len(boxes) > 0:
        clses = boxes.cls.tolist()
        confs = boxes.conf.tolist()
        xyxys = boxes.xyxy.tolist()
        ids_t = boxes.id  # may be None initially

        ids = ids_t.tolist() if ids_t is not None else [None] * len(clses)

        for cls_id, conf, xyxy, track_id in zip(clses, confs, xyxys, ids):
            raw_label = names.get(int(cls_id), str(cls_id))
            mapped = classify_label(raw_label)
            if mapped is None or track_id is None:
                # Skip untracked or non-mask classes
                continue

            # count for current frame UI
            if mapped == "with_mask":
                frame_with += 1
            else:
                frame_without += 1

            prev = last_status_by_id.get(track_id)
            # Trigger events only when first seen OR status changed
            if prev is None:
                last_status_by_id[track_id] = mapped
                if mapped == "with_mask":
                    unique_with.add(track_id)
                else:
                    unique_without.add(track_id)
                    no_mask_event_happened = True
                log_detection(CSV_PATH, "appear", track_id, mapped, conf, xyxy)

            elif prev != mapped:
                # status switch event
                last_status_by_id[track_id] = mapped
                if mapped == "with_mask":
                    unique_with.add(track_id)
                else:
                    unique_without.add(track_id)
                    no_mask_event_happened = True
                log_detection(CSV_PATH, "status_change", track_id, mapped, conf, xyxy)

    # Unique totals for session
    total_unique_with = len(unique_with)
    total_unique_without = len(unique_without)
    total_unique = total_unique_with + total_unique_without
    compliance = (total_unique_with / total_unique) if total_unique > 0 else 1.0

    # Audio alert (debounced) on any new/no-mask event
    if no_mask_event_happened and (datetime.now() - last_beep_time >= timedelta(seconds=ALERT_COOLDOWN_SEC)):
        beep()
        last_beep_time = datetime.now()

    # ====== UI Overlays ======
    cv2.putText(annotated, f"Frame: with={frame_with}  without={frame_without}", (12, 24),
                FONT, 0.7, (200, 200, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"Unique: with={total_unique_with}  without={total_unique_without}", (12, 48),
                FONT, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    draw_compliance_bar(annotated, compliance, origin=(12, 76), width=280, height=18)
    cv2.putText(annotated, "Press 'q' to quit", (12, 108), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow(WINDOW_NAME, annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
