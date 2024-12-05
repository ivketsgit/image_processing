import cv2
import numpy as np
from collections import defaultdict

from add_noise_to_video import add_noise_to_video
from median_background import median_background_estimation
from clusters import link_clusters, denoise_clusters
from denoise_techniques import calc_avg_static_part, calc_median_static_part
from mask_and_squars import merge_kernels_function, calc_mask, calc_squars_around_moving_parts, calc_frames_avgs_element
from psnr_and_display import calc_psnr, display, load_ref_and_noisy_frames


def add_denoised_moving_to_background(track_objects,add_background_of_bm4d, avg_frame):
    objects = track_objects[-1]

    for obj in objects:
        x, y, w, h = obj[:4]
        rect = obj[6]     
        #prev_frame[y : y + h, x : x + w] = rect
        
        if add_background_of_bm4d:
            avg_frame[y : y + h, x : x + w] = rect
        else:
            mask = obj[7]     
            mask_inv = mask == 0    
            avg_frame[y : y + h, x : x + w] = avg_frame[y : y + h, x : x + w] * mask_inv + cv2.bitwise_and(rect, mask)


def calc_avg_frame(frame_og, frames_avgs, avg_size, median_frame, background_denoise):
    #use local temporal average  (werkt gelijk beter) (might be better for smaller windows)
    if background_denoise == 0:
        avg_frame = calc_avg_static_part(frame_og, frames_avgs, avg_size)
    #use local temporal average  (might scale better for larger windows)
    elif background_denoise == 1:
        avg_frame = calc_median_static_part(frame_og, frames_avgs, avg_size)
    #use globel median (slow moving parts will disapair)
    elif background_denoise == 2:
        avg_frame = median_frame.copy()
    return avg_frame


def frame_differencing(window_size=5, avg_size=10, ealry_stop_step=10, merge_kernels=True, add_background_of_bm4d=False, background_denoise=1,moving_part_denoise=0,mask_over_moving_part_is_square=False, fill_subvideos=True):
    cap = cv2.VideoCapture("videos/noisy_vtest.avi")
    current_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)#find start of caps pointer
    median_frame = median_background_estimation(cap)
    cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)#return caps pointer to te start
    
    gray_median_frame = cv2.cvtColor(median_frame, cv2.COLOR_BGR2GRAY)
    track_objects = []  # Sliding window
    linked_with = defaultdict(list)
    frame_og = median_frame.copy()
    frames_avgs = []
    past_frames = []
    start_up = False
    store_denoised_frames = []
    i = 0
    while True:
        if len(track_objects) == window_size:
            start_up = True
            # Perform analysis only when the sliding window is full
            linked_with.clear()
            clusters = link_clusters(linked_with, track_objects)
            print("start denoising")
            denoise_clusters(clusters, track_objects,moving_part_denoise)
            print("done")


        if start_up:    
            avg_frame = calc_avg_frame(frame_og, frames_avgs, avg_size, median_frame, background_denoise)
            
        ret, frame_og = cap.read()
        if not ret or i > ealry_stop_step:
            break

        large_contours = calc_mask(frame_og, gray_median_frame, merge_kernels)

        current_frame_objects, mask = calc_squars_around_moving_parts(large_contours, frame_og, mask_over_moving_part_is_square)
        
        calc_frames_avgs_element(mask, frame_og, frames_avgs)

        if start_up:
            add_denoised_moving_to_background(track_objects,add_background_of_bm4d, avg_frame)
            
                        

        # Update the sliding window
        track_objects.append(current_frame_objects)
        if len(track_objects) > window_size:  
            track_objects.pop(0)

        if start_up:
            store_denoised_frames.append(avg_frame)
            #cv2.imshow("avg_frame",avg_frame)
            #cv2.imshow("prev_frame",prev_frame)
            #cv2.waitKey(0)
        i += 1
    cap.release()
    cv2.destroyAllWindows()

    return store_denoised_frames


if __name__ == "__main__":
    input_video = "videos/vtest.avi"  # Original video path
    noisy_video = "videos/noisy_vtest.avi"  # Path to save the noisy video

    #add_noise_to_video(
    #    input_video, noisy_video, mean=0, var=0.02
    #)

    store_ref_frames, store_noisy_frames = load_ref_and_noisy_frames(input_video, noisy_video)


    # Process the noisy video with the denoising pipeline
    setting = {"window_size":5, 
               "avg_size":10, 
               "ealry_stop_step":10, 
               "merge_kernels":True, 
               "add_background_of_bm4d":False, 
               "background_denoise":1,
               "moving_part_denoise":0,
               "mask_over_moving_part_is_square":False,
               "fill_subvideos":True}
    store_denoised_frames = frame_differencing(**setting)
    calc_psnr(store_ref_frames, store_denoised_frames)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    
