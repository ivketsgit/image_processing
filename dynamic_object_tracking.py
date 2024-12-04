import cv2
import numpy as np
from collections import defaultdict

from add_noise_to_video import add_noise_to_video
from median_background import median_background_estimation
from clusters import link_clusters, denoise_clusters
from denoise_techniques import calc_avg_static_part
from mask_and_squars import merge_kernels_function, calc_mask, calc_squars_around_moving_parts


def frame_differencing(window_size=5, avg_size=5, merge_kernels=True):
    cap = cv2.VideoCapture("videos/noisy_vtest.avi")
    current_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)#find start of caps pointer
    median_frame = median_background_estimation(cap)
    cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)#return caps pointer to te start
    
    gray_median_frame = cv2.cvtColor(median_frame, cv2.COLOR_BGR2GRAY)
    track_objects = []  # Sliding window
    linked_with = defaultdict(list)
    frame_og = median_frame.copy()
    frames_avgs = []
    start_up = False
    store_denoised_frames = []
    i = 0
    while True:
        if len(track_objects) == window_size:
            start_up = True
            # Perform analysis only when the sliding window is full
            linked_with.clear()
            clusters = []
            link_clusters(linked_with, track_objects, clusters)
            print("start denoising")
            denoise_clusters(clusters, track_objects)
            print("done")


        if start_up:    
            avg_frame = calc_avg_static_part(frame_og, frames_avgs)
            avg_frame = median_frame

        prev_frame = frame_og
        ret, frame_og = cap.read()
        if not ret or i > 10:
            print(i)
            break

        large_contours = calc_mask(frame_og, gray_median_frame, merge_kernels)

        current_frame_objects = []
        mask = calc_squars_around_moving_parts(large_contours, current_frame_objects,frame_og)
        
        reverse_mask = mask == 0
        masked_frame = frame_og * reverse_mask
        frames_avgs.append([masked_frame, reverse_mask])

        if len(track_objects) > 0:
            objects = track_objects[-1]

            for obj in objects:
                x, y, w, h = obj[:4]
                rect = obj[6]                
                prev_frame[y : y + h, x : x + w] = rect
                if start_up:  
                    avg_frame[y : y + h, x : x + w] = rect

        # Update the sliding window
        track_objects.append(current_frame_objects)
        if len(track_objects) > window_size:  
            track_objects.pop(0)

        if start_up:
            store_denoised_frames.append(avg_frame)
        i += 1
    cap.release()
    cv2.destroyAllWindows()

    return store_denoised_frames

def calc_psnr(store_ref_frames, store_denoised_frames):
    store_ref_frames = store_ref_frames[5:5+len(store_denoised_frames)]
    #print(len(store_denoised_frames))
    store_denoised_frames = store_denoised_frames
    psnr_per_frame = []
    for ref_frame, denoised_frame in zip(store_ref_frames, store_denoised_frames):
        mse = np.mean((ref_frame - denoised_frame) ** 2)
        if mse == 0:
            return float('inf')  # Return infinity if images are identical
        
        # Maximum possible pixel value
        max_pixel = 255.0  # Adjust if using a different range
        psnr = 10 * np.log10((max_pixel ** 2) / mse)
        psnr_per_frame.append(psnr)
    print("psnr_per_frame = ",psnr_per_frame)

    mse = 0
    for ref_frame, denoised_frame in zip(store_ref_frames, store_denoised_frames):
        mse += np.mean((ref_frame - denoised_frame) ** 2)
    if mse == 0:
        return float('inf')  # Return infinity if images are identical
    mse/len(store_ref_frames)
    # Maximum possible pixel value
    max_pixel = 255.0  # Adjust if using a different range
    psnr_total = 10 * np.log10((max_pixel ** 2) / mse)
    print("psnr_total = ",psnr_total)
    
def display(store_ref_frames, store_denoised_frames):
    print(len(store_ref_frames),len(store_denoised_frames))
    frame_index = 0
    min_index = 0
    print(store_ref_frames)
    print(store_denoised_frames)
    max_index = min(len(store_ref_frames),len(store_denoised_frames))-1
    while True:
        print("frame_idex = ",frame_index)
        cv2.imshow("ref_frames", store_ref_frames[frame_index])
        cv2.imshow("denoised_frames", store_denoised_frames[frame_index])
        key = cv2.waitKey(0) & 0xFF  # Wait for a key press
        if key == ord('e') and frame_index < max_index:  # If 'a' key is pressed
            frame_index += 1
        elif key == ord('a') and frame_index > min_index:  # If 'e' key is pressed
            frame_index -= 1
        elif key == ord('q'):  # Exit the loop if 'q' is pressed
            break

if __name__ == "__main__":
    input_video = "videos/vtest.avi"  # Original video path
    noisy_video = "videos/noisy_vtest.avi"  # Path to save the noisy video
    cap = cv2.VideoCapture(input_video)
    store_ref_frames = []
    while True:
        ret, frame_og = cap.read()
        if not ret:
            break
        store_ref_frames.append(frame_og)
    cap.release()
    
    #add_noise_to_video(
    #    input_video, noisy_video, mean=0, var=0.02
    #)

    # Process the noisy video with the denoising pipeline
    store_denoised_frames = frame_differencing()
    calc_psnr(store_ref_frames, store_denoised_frames)
    display(store_ref_frames, store_denoised_frames)
    
