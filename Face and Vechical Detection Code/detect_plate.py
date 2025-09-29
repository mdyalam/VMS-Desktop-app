#vehicle detection
from ultralytics import YOLO
import cv2
from paddleocr import PaddleOCR
from difflib import SequenceMatcher
import numpy as np

# Load YOLOv8 model
model = YOLO("best.pt")

# Initialize PaddleOCR (en for English)
ocr = PaddleOCR(use_angle_cls=True, lang='en')  

# Plate to match
db_no_plate = "MH12DE1433"

# Start video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Text correction map for common OCR errors
def correct_plate_text(text):
    corrections = {
        'I': '1', 'L': '1',
        'Z': '2', 'S': '5',
        'O': '0', 'B': '8',
        'Q': '0'
    }
    return ''.join([corrections.get(char, char) for char in text])

def is_similar(a, b, threshold=0.85):
    return SequenceMatcher(None, a, b).ratio() > threshold

def preprocess_plate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # Sharpen image
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(resized, -1, kernel)

    # Adaptive thresholding
    thresh = cv2.adaptiveThreshold(sharpened, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 17, 8)
    return thresh

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(source=frame, conf=0.3, verbose=False)

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cropped_plate = frame[y1:y2, x1:x2]

            if cropped_plate.size == 0:
                continue

            # Preprocess cropped image before OCR
            preprocessed_img = preprocess_plate(cropped_plate)

            # Use PaddleOCR on preprocessed image
            result_ocr = ocr.predict(cropped_plate)
            # print("OCR Raw Output:", result_ocr)
            if result_ocr and result_ocr[0]:
                text = result_ocr[0]['rec_texts'][0]
            else:
                text = "UNKNOWN"
                
            
            # text = text.upper().strip().replace(' ', '')
            corrected_text = correct_plate_text(text)

            # Draw results on the frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, corrected_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 155, 255), 2)

            # print(f"Detected: {text} → Corrected: {corrected_text}")

            # if is_similar(corrected_text, db_no_plate, threshold=0.87):
            #     print(f"✅ Match Found: {corrected_text}")
            #     cap.release()
            #     cv2.destroyAllWindows()
            #     exit()

    # Display the live annotated frame
    cv2.imshow("Real-Time Plate Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


