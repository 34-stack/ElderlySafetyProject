import cv2
from ultralytics import YOLO

# ----------------------------
# Step 1: Input source
# ----------------------------
source = 0  # 0 for webcam, or "sample_video.mp4"
cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Cannot open video or webcam")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ----------------------------
# Step 2: Video writer
# ----------------------------
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('fall_detection_output.avi', fourcc, 20.0, (640, 480))

# ----------------------------
# Step 3: Load YOLOv8 Pose model
# ----------------------------
model = YOLO("yolov8n-pose.pt")  # fast & small

# ----------------------------
# Step 4: Main loop
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    results = model.predict(frame, verbose=False)

    posture_text = "Unknown"

    for r in results:
        keypoints = r.keypoints.xy
        if len(keypoints) > 0:
            for person in keypoints:
                # Shoulders and hips
                left_shoulder = person[5]
                right_shoulder = person[6]
                left_hip = person[11]
                right_hip = person[12]

                shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
                hip_y = (left_hip[1] + right_hip[1]) / 2

                vertical_diff = hip_y - shoulder_y

                # Posture classification
                if abs(vertical_diff) < 50:
                    posture_text = "Fall/Lying"
                    cv2.putText(frame, "Fall Detected!", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                elif vertical_diff > 100:
                    posture_text = "Standing"
                else:
                    posture_text = "Sitting"

                # Draw posture text
                cv2.putText(frame, f"Posture: {posture_text}", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Draw skeleton keypoints
                for x, y in person:
                    cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)

    # Display
    cv2.imshow("Elderly Safety Monitoring", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------------------
# Step 5: Cleanup
# ----------------------------
cap.release()
out.release()
cv2.destroyAllWindows()
