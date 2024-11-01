import cv2
import os
import numpy as np
from read_video import *

def optical_flow(video):
    video_path = os.path.join("videos",video)
    cap = cv2.VideoCapture(video_path)

    # Parameters for Shi-Tomasi corner detection
    feature_params = dict(maxCorners=100,
                        qualityLevel=0.3,
                        minDistance=7,
                        blockSize=7)

    # Parameters for Lucas-Kanade optical flow
    lk_params = dict(winSize=(15, 15),
                    maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    # Create random colors for tracking points
    color = np.random.randint(0, 255, (100, 3))

    # Read the first frame and detect initial points
    ret, old_frame = cap.read()
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

    # Create a mask image for drawing
    mask = np.zeros_like(old_frame)

    # Threshold for acceptable movement
    max_movement = 15  # Adjust this value as needed

    while True:
        ret, frame = cap.read()
        if not ret:
            print('No frames grabbed!')
            break
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculate optical flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

        # Check if there are good points
        if p1 is not None:
            good_new = []
            good_old = []

            # Calculate distances and filter points based on movement threshold
            for i, (new, old) in enumerate(zip(p1, p0)):
                a, b = new.ravel()
                c, d = old.ravel()
                distance = np.sqrt((a - c) ** 2 + (b - d) ** 2)
                if distance <= max_movement:  # Keep only points with acceptable movement
                    good_new.append(new)
                    good_old.append(old)

            # Convert lists back to NumPy arrays
            good_new = np.array(good_new).reshape(-1, 1, 2)
            good_old = np.array(good_old).reshape(-1, 1, 2)

            # Draw the tracks
            for i, (new, old) in enumerate(zip(good_new, good_old)):
                a, b = new.ravel()
                c, d = old.ravel()
                mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), color[i].tolist(), 2)
                frame = cv2.circle(frame, (int(a), int(b)), 5, color[i].tolist(), -1)

            img = cv2.add(frame, mask)
            cv2.imshow('frame', img)

            # Update the previous frame and points
            old_gray = frame_gray.copy()
            p0 = good_new

        # Exit if ESC key is pressed
        if cv2.waitKey(30) & 0xff == 27:
            break

    cv2.destroyAllWindows()
    cap.release()

video = "slow_traffic_small.mp4"
optical_flow(video)