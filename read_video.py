import cv2
import numpy as np
#import os

video = "video.mp4"
#video_path = os.join("videos",video)
output_path = 'videos/output_video.mp4'  # desired output path
def read_video(video_pad):
    cap = cv2.VideoCapture(video_pad)

def get_video_info(cap):
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return frame_width, frame_height, fps, frame_count

def write_video(cap, output_path):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    frame_width, frame_height, fps, frame_count = get_video_info(cap)
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    frame_index = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        out.write(frame)
        frame_index += 1

    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()