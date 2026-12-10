import cv2
import os

from ultralytics import YOLO

model = YOLO("best.pt")  
input_folder = "input/"
output_folder = "cropped/"

def receipt_crop():

    if not os.path.exists(input_folder):
        print("\"input/\" folder does not exist")
        exit()
    if not os.listdir(input_folder):
        print("Folder is empty")
        exit()

    results = model.predict(
        source=input_folder, 
        conf=0.7, 
        save=True, 
        imgsz=640,
    )

    os.makedirs(output_folder, exist_ok=True)

    for result in results:
        boxes = result.boxes
        image = result.orig_img

        for i, box in enumerate(boxes):
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            cropped = image[y1:y2, x1:x2]
            filename = os.path.basename(result.path)
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, cropped)

            print(f"Class: {model.names[class_id]}, Confidence: {confidence:.2f}, Coordinates: {x1} {y1} {x2} {y2}")

    print("Cropping done!")

if __name__ == "__main__":
    receipt_crop()