from pathlib import Path
import csv
from ultralytics import YOLO
from src.config import RAW_IMAGES_DIR, DATA_DIR

PRODUCT_CLASSES = {"bottle", "cup", "box", "cell phone", "vase"}
PERSON_CLASSES = {"person"}

def categorize(labels: set[str]) -> str:
    has_person = bool(labels & PERSON_CLASSES)
    has_product = bool(labels & PRODUCT_CLASSES)

    if has_person and has_product:
        return "promotional"
    if has_product:
        return "product_display"
    if has_person:
        return "lifestyle"
    return "other"

def run_detection(model_path: str = "yolov8n.pt") -> Path:
    model = YOLO(model_path)
    out_path = DATA_DIR / "processed" / "yolo_detections.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for image in RAW_IMAGES_DIR.glob("*/*.jpg"):
        channel_name = image.parent.name
        message_id = int(image.stem)
        results = model(str(image), verbose=False)
        labels = set()

        for result in results:
            names = result.names

            for box in result.boxes:
                class_name = names[int(box.cls[0])]
                confidence = float(box.conf[0])
                labels.add(class_name)

                rows.append({
                    "message_id": message_id,
                    "channel_name": channel_name,
                    "image_path": str(image),
                    "detected_class": class_name,
                    "confidence_score": round(confidence, 4),
                    "image_category": "pending",
                })

        category = categorize(labels)

        for row in rows:
            if row["message_id"] == message_id and row["channel_name"] == channel_name:
                row["image_category"] = category

        if not labels:
            rows.append({
                "message_id": message_id,
                "channel_name": channel_name,
                "image_path": str(image),
                "detected_class": "none",
                "confidence_score": 0,
                "image_category": "other",
            })

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "message_id",
                "channel_name",
                "image_path",
                "detected_class",
                "confidence_score",
                "image_category",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return out_path

if __name__ == "__main__":
    print(run_detection())
