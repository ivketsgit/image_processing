import cv2

def rgb_to_hsv(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)