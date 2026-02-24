from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import numpy as np
import cv2
from collections import Counter

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("best.pt")
print("YOLO model loaded successfully.")



danger_objects = ["car", "bus", "truck", "motorbike"]


def generate_narration(detections, frame_width):

    if not detections:
        return "I cannot see any object in front of you"

    narration_parts = []

    for obj, x_center, box_area in detections:

        
        if x_center < frame_width / 3:
            position = "on your left"
        elif x_center < 2 * frame_width / 3:
            position = "in front of you"
        else:
            position = "on your right"

        
        if box_area > 120000:
            distance = "very close"
        elif box_area > 50000:
            distance = "near"
        else:
            distance = "far"

        
        if obj in danger_objects and distance in ["very close", "near"]:
            return f"Warning! {obj} {position}, {distance}."

        narration_parts.append(f"{obj} {position}, {distance}")

    
    unique_descriptions = list(set(narration_parts))

    return "I see " + ", ".join(unique_descriptions)



@app.post("/detect")
async def detect_object(file: UploadFile = File(...)):
    try:
        contents = await file.read()

        
        np_array = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

        frame_height, frame_width, _ = frame.shape

       
        results = model(frame, verbose=False)

        detections = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]

                

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x_center = (x1 + x2) // 2
                box_area = (x2 - x1) * (y2 - y1)

                detections.append((label, x_center, box_area))

        narration = generate_narration(detections, frame_width)

        return {
            "status": "success",
            "narration": narration,
            "objects_detected": len(detections)
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
