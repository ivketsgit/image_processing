import cv2
import numpy as np
from skimage.util import random_noise

def add_gaussian_noise(frame, mean=0, var=0.01):
    """
    Adds Gaussian noise to a single frame.

    Output: noisy_frame
    """
    frame_normalized = frame / 255.0

    noisy_frame = random_noise(frame_normalized, mode="gaussian", mean=mean, var=var)

    noisy_frame = np.clip(noisy_frame * 255, 0, 255).astype(np.uint8)

    return noisy_frame


def add_noise_to_video(input_video_path, output_video_path, **noise_params):
    """
    adds noise to a video and saves the noisy video to a file
    """

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open input video file.")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(
        output_video_path, fourcc, frame_rate, (frame_width, frame_height)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        noisy_frame = add_gaussian_noise(frame, **noise_params)

        out.write(noisy_frame)

    cap.release()
    out.release()