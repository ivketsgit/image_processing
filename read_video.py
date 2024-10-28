import cv2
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

