import cv2
import time
import numpy as np
from ultralytics import YOLO

# 1. Load your trained model (make sure best.pt is in the same folder)
model = YOLO('best.pt') 

# 2. Open Webcam
cap = cv2.VideoCapture(0)

phone_start_time = None
ALLOWED_PHONE_TIME = 4.0 # Seconds before the alarm triggers

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run YOLO detection
    results = model(frame)
    
    phone_detected = False
    
    # Check if a phone is in the frame
    for r in results:
        for box in r.boxes:
            # Assuming 'phone' is class 0 or class 1. Check your Roboflow dataset classes!
            # If your dataset has multiple classes, print(r.names) to find the phone ID.
            cls_name = model.names[int(box.cls[0])].lower()
            if 'phone' in cls_name or 'cell' in cls_name: 
                phone_detected = True

    # --- THE DISTRACTION LOGIC ---
    if phone_detected:
        if phone_start_time is None:
            phone_start_time = time.time() # Start stopwatch
        
        elapsed_time = time.time() - phone_start_time
        
        # Draw a countdown timer on the screen
        cv2.putText(frame, f"Distraction Timer: {elapsed_time:.1f}s", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)

        # Trigger Alarm if over threshold
        if elapsed_time > ALLOWED_PHONE_TIME:
            # Create a red overlay
            red_overlay = np.zeros_like(frame)
            red_overlay[:] = (0, 0, 255) # BGR for Red
            # Blend the red overlay with the actual camera frame
            frame = cv2.addWeighted(frame, 0.6, red_overlay, 0.4, 0)
            
            # Put giant warning text
            cv2.putText(frame, "PUT THE PHONE DOWN!", (50, 250), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 4)
            cv2.putText(frame, "GET BACK TO WORK!", (80, 320), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 4)
    else:
        # Reset timer if phone is put away
        phone_start_time = None

    # Draw standard YOLO bounding boxes
    annotated_frame = results[0].plot()
    
    # Combine the YOLO boxes with our red flash logic
    if phone_detected and elapsed_time > ALLOWED_PHONE_TIME:
        # If alarm is active, show the red flashed frame with boxes
        final_frame = cv2.addWeighted(annotated_frame, 0.7, frame, 0.3, 0)
    else:
        # Otherwise just show normal detections
        final_frame = annotated_frame

    cv2.imshow("Productivity Enforcer", final_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()