import zipfile

from ultralytics import YOLO

def main():
    with zipfile.ZipFile("Receipt_Detection_Dataset_for_YOLO.zip", "r") as zip:
        zip.extractall()

    model = YOLO("yolov8n.pt")

    results = model.train(
        data="ReceiptDetectionDatasetforYOLO/dataset.yaml",
        epochs=30,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        project="runs/detect",
        name="receipt_detector",
        patience=5
    )

if __name__ == "__main__":
    main()