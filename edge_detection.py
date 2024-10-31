import cv2
import os
from read_video import *

def edge_detection(video, type):
    video_path = os.path.join("videos",video)
    cap = read_video(video_path)

    while(1):
        ret, frame = cap.read()
        if not ret:
            print('No frames grabbed!')
            break

        # Convert to graycsale
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Blur the image for better edge detection
        frame_blur = cv2.GaussianBlur(frame_gray, (3,3), 0) 

        match type:
            case 0:
                type_edge_detection = cv2.Sobel(src=frame_blur, ddepth=cv2.CV_64F, dx=1, dy=0, ksize=5) # Sobel Edge Detection on the X axis
            case 1:
                type_edge_detection = cv2.Sobel(src=frame_blur, ddepth=cv2.CV_64F, dx=0, dy=1, ksize=5) # Sobel Edge Detection on the Y axis
            case 2:
                type_edge_detection = cv2.Sobel(src=frame_blur, ddepth=cv2.CV_64F, dx=1, dy=1, ksize=5) # Combined X and Y Sobel Edge Detection
            case 3:
                type_edge_detection = cv2.Canny(image=frame_blur, threshold1=100, threshold2=200) # Canny Edge Detection
            case _:
                raise ValueError('wrong type edge_detection')

        cv2.imshow('frame', type_edge_detection)
        k = cv2.waitKey(30) & 0xff
        if k == 27:
            break

    cv2.destroyAllWindows()

video = "video.mp4"
edge_detection(video,1)