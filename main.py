import cv2
import os

# 1. Load your downloaded video
video_source = "test_video.mp4" 
cap = cv2.VideoCapture(video_source)

# Create a folder for your screenshots (Evidence)
if not os.path.exists('detected_anomalies'):
    os.makedirs('detected_anomalies')

# 2. Setup the Anomaly Detector (MOG2 is great for CPUs)
fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)

print("System Active... Press 'q' to stop.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Shrink video to make it run faster on your CPU
    frame = cv2.resize(frame, (640, 480))
    
    # Apply motion detection
    fgmask = fgbg.apply(frame)
    
    # Find contours (moving objects)
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        # If movement is big enough, box it!
        if cv2.contourArea(cnt) > 1500:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, "ANOMALY DETECTED", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Save a screenshot to show Mam
            cv2.imwrite("detected_anomalies/proof.png", frame)

    # Show the result
    cv2.imshow('SDA Anomaly System', frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done! Check the 'detected_anomalies' folder.")