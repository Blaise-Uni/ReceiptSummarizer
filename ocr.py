import easyocr
import cv2
import json
import os

reader = easyocr.Reader(["hu", "en"])

def run_ocr(img="cropped/receipt.jpg"):
    if not os.path.isfile(img):
        print("File does not exist.")
        exit()

    img = prepare_img(img)
    print("Clahe applied")
    segmentation(img)
    print("Segmentation complete")
    extract_text_JSON()
    print("Texts from image segments complete")

def prepare_img(img):
    img = cv2.imread(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe.apply(gray)
    
def segmentation(img):
    dirname = "segments"
    os.makedirs(dirname, exist_ok=True)
    results = reader.readtext(
        img,
        detail=1,
        paragraph=True
    )
    for i, (bbox, text) in enumerate(results):
        coordinates = [(int(x), int(y)) for x, y in bbox]
        path = "cropped/bounding_boxes.jpg"
        draw_bounding_boxes(path, img, coordinates)
        x1 = min(x for x, y in coordinates)
        y1 = min(y for x, y in coordinates)
        x2 = max(x for x, y in coordinates)
        y2 = max(y for x, y in coordinates)
        segment = img[y1:y2, x1:x2]
        cv2.imwrite(f"segments/segment_{i}.jpg", segment)

def draw_bounding_boxes(path, img, coordinates):
    for i in range(4):
        cv2.line(
            img,
            coordinates[i],
            coordinates[(i + 1) % 4],
            (0, 255, 0),
            2
        )
    cv2.imwrite(path, img)

def extract_text_JSON():
    os.makedirs("ocr_data", exist_ok=True)
    dir = "segments"
    for i, file in enumerate(os.listdir(dir)):
        path = os.path.join(dir, file)
        img = cv2.imread(path)
        results = reader.readtext(img, detail=1, link_threshold=0.3, mag_ratio=1.5)

        ocr_output = list()
        for bbox, text, confidence in results:
            coordinates = [(int(x), int(y)) for x, y in bbox]
            bounding_box_path = f"cropped/segment_bounding_boxes_{i}.jpg"
            draw_bounding_boxes(bounding_box_path, img, coordinates)

            ocr_output.append({
                "text": text,
                "confidence": confidence,
                "boundingBox": coordinates
            })

        with open(f"ocr_data/box_{i}.json", "w") as output_file:
            json.dump(ocr_output, output_file, indent=4)


if __name__ == "__main__":
    run_ocr()