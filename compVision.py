import time
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

latest_result = None

def save_result(result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result

model_path = "tasks/hand_landmarker.task"

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

mp_drawing = mp.tasks.vision.drawing_utils
mp_connections = mp.tasks.vision.HandLandmarksConnections

options = HandLandmarkerOptions( #Hand Landmarker configuration options @ developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python#configuration_options
    base_options = BaseOptions(model_asset_path=model_path),
    running_mode = VisionRunningMode.LIVE_STREAM,
    num_hands = 2,
    result_callback = save_result,
    )

cam = cv.VideoCapture(0) #Opens default cam, 0 is the camera index (default) and returns a VideoCapture object

with HandLandmarker.create_from_options(options) as recognizer:
    while cam.isOpened():
        success, frame = cam.read() 

        if not success:
            print("Error: Could not read frame")
            continue  

        frame = cv.flip(frame, 1) #mirror the frame to counter camera mirror effect
        cv2mp_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB) #Converts the frame from BGR to RGB since OpenCV uses BGR by default and Mediapipe uses RGB
        mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = cv2mp_frame) #MP image format
        timestamp_ms = int(time.time() * 1000) #use python time module to get time in secs then convert to ms for MP timestamp + remove decimal part
        recognizer.detect_async(mp_image, timestamp_ms)

        if latest_result and latest_result.hand_landmarks:
            for hand_landmarks in latest_result.hand_landmarks:
                mp_drawing.draw_landmarks(
                    image = frame,
                    landmark_list = hand_landmarks,
                    connections = mp_connections.HAND_CONNECTIONS,
                )

        cv.imshow('Video', frame)

        if cv.waitKey(10) & 0xFF == ord('q'):
            break

cam.release() 
cv.destroyAllWindows()
        