import cv2
import numpy as np

def median_background_estimation(cap, num_samples=15):
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = np.random.choice(frame_count, num_samples, replace=False)

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frames.append(frame)

    return np.median(frames, axis=0).astype(np.uint8)
