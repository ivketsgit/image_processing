import cv2
import numpy as np
from collections import defaultdict
from skimage import img_as_float, img_as_ubyte
from skimage.util import random_noise
import bm4d
from multiprocessing import Pool
from threading import Thread
import vnlb
import torch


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


def is_point_in_square(dot_center, corners):
    return (
        corners[0] <= dot_center[0] <= corners[2]
        and corners[1] <= dot_center[1] <= corners[3]
    )


def apply_bm4d_denoising_5_frames(frame_array):
    """
    BM4D denoising to a 5-frame array, channels separate

    """
    frame_array_float = img_as_float(frame_array)

    num_frames, height, width, channels = frame_array.shape

    # Check if we have at least 5 frames (for sliding window)
    if num_frames < 5:
        raise ValueError("Expected at least 5 frames, but got fewer.")

    # Split the frame array into individual channels
    red_channel = frame_array_float[..., 0]  # Red channel
    green_channel = frame_array_float[..., 1]  # Green channel
    blue_channel = frame_array_float[..., 2]  # Blue channel
    
    # Apply BM4D denoising to each channel independently
    try:
        transposed_array_red = np.transpose(red_channel, (1, 2, 0))
        transposed_array_green = np.transpose(green_channel, (1, 2, 0))
        transposed_array_blue = np.transpose(blue_channel, (1, 2, 0))

        red_denoised = bm4d.bm4d(transposed_array_red, sigma_psd=0.1)
        green_denoised = bm4d.bm4d(transposed_array_green, sigma_psd=0.1)
        blue_denoised = bm4d.bm4d(transposed_array_blue, sigma_psd=0.1)

        red_denoised = np.transpose(red_denoised, (2, 0, 1))
        green_denoised = np.transpose(green_denoised, (2, 0, 1))
        blue_denoised = np.transpose(blue_denoised, (2, 0, 1))
    except Exception as e:
        raise RuntimeError(f"BM4D failed with error: {e}")

    # Ensure the denoised channels match the original shape (height, width)
    #red_denoised_resized = cv2.resize(red_denoised, (width, height))
    #green_denoised_resized = cv2.resize(green_denoised, (width, height))
    #blue_denoised_resized = cv2.resize(blue_denoised, (width, height))

    
    #print("blue_denoised.shape = ", blue_denoised_resized.shape)

    # Combine the denoised channels back into a single image
    denoised_volume = np.stack(
        [red_denoised, green_denoised, blue_denoised], axis=-1
    )

    # Clip values to ensure they are within the valid range [0, 1]
    denoised_volume = np.clip(denoised_volume, 0, 1)

    # Convert back to uint8 (0-255 range)
    return img_as_ubyte(denoised_volume)  # Convert back to uint8


def link_clusters(linked_with, track_objects, clusters):
    # Link objects between frames in the sliding window
    for i in range(len(track_objects)):
        for j in range(i + 1, len(track_objects)):
            for obj_idx, obj in enumerate(track_objects[i]):
                for other_idx, other_obj in enumerate(track_objects[j]):
                    if is_point_in_square(
                        obj[4], other_obj[5]
                    ) or is_point_in_square(other_obj[4], obj[5]):
                        linked_with[(i, obj_idx)].append((j, other_idx))
                        linked_with[(j, other_idx)].append((i, obj_idx))
    # Group related objects into clusters
    visited = set()
    for key in linked_with:
        if key not in visited:
            stack = [key]
            cluster = []
            while stack:
                node = stack.pop()
                if node not in visited:
                    visited.add(node)
                    cluster.append(node)
                    stack.extend(linked_with[node])
            clusters.append(cluster)


def merge_kernels_function(mask):
    kernel_dilate = np.ones((15, 15), np.uint8)
    mask_dilated = cv2.dilate(mask, kernel_dilate)
    kernel_erode = np.ones((12, 12), np.uint8)
    mask_reduced = cv2.erode(mask_dilated, kernel_erode)

    #create contours around merged masks
    contours, _ = cv2.findContours(mask_reduced, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return contours


def calc_mask(frame_og, gray_median_frame, merge_kernels):
    frame = cv2.cvtColor(frame_og, cv2.COLOR_BGR2GRAY)
    blured_frame = cv2.GaussianBlur(frame, (5, 5), 0)

    dframe = cv2.absdiff(blured_frame, gray_median_frame)
    _, dframe = cv2.threshold(dframe, 50, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dframe = cv2.morphologyEx(dframe, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        dframe, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    mask = np.zeros_like(frame)
    cv2.drawContours(mask, contours, contourIdx=-1, color=255, thickness=cv2.FILLED)

    #merge close masks
    if merge_kernels:
        contours = merge_kernels_function(mask)

    large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 50]
    return large_contours


def denoise_clusters(clusters, track_objects):
    # Process clusters
    def denoise_clusters_multithread(cluster):
        corners = [
            float("inf"),
            float("inf"),
            0,
            0,
        ]  # x_min, y_min, x_max, y_max
        for frame_idx, obj_idx in cluster:
            x, y, w, h = track_objects[frame_idx][obj_idx][:4]
            corners[0] = min(corners[0], x)
            corners[1] = min(corners[1], y)
            corners[2] = max(corners[2], x + w)
            corners[3] = max(corners[3], y + h)

        size_x = corners[2] - corners[0]
        size_y = corners[3] - corners[1]
        array = np.zeros(
            (len(track_objects), size_y, size_x, 3), dtype=np.uint8
        )
        masks = np.zeros(
            (len(track_objects), size_y, size_x), dtype=np.uint8
        )

        for frame_idx, obj_idx in cluster:
            x, y, w, h = track_objects[frame_idx][obj_idx][:4]
            target_region = array[
                frame_idx,
                y - corners[1] : y + h - corners[1],
                x - corners[0] : x + w - corners[0],
            ]
            object_region = track_objects[frame_idx][obj_idx][6]  # This is assumed to be the region of the object (shape: h, w, 3)

            if isinstance(object_region, torch.Tensor):
                # Move to CPU if it's on GPU, then convert to NumPy
                object_region_np = object_region.cpu().numpy()
            else:
                object_region_np = object_region  # If it's already a NumPy array

            # Resize the object region to match the target region size
            object_region_resized = cv2.resize(
                object_region_np, (target_region.shape[1], target_region.shape[0])
            )

            # Now we can safely assign the resized object region to the target region
            target_region[:] = object_region_resized

        # Apply BM4D denoising to the 5-frame array (volume)
        denoised_array = ML_denoising_5_frames(array)

        # Place denoised objects back on the frame
        for frame_idx, obj_idx in cluster:
            x, y, w, h = track_objects[frame_idx][obj_idx][:4]
            track_objects[frame_idx][obj_idx][6] = denoised_array[
                frame_idx, y - corners[1]:y + h - corners[1], x - corners[0] : x + w - corners[0], :
            ]
        return 1
    for cluster in clusters:
        denoise_clusters_multithread(cluster)
    #Parallel(n_jobs=8)(delayed(denoise_clusters_multithread)(cluster) for cluster in clusters)


def calc_squars_around_moving_parts(large_contours, current_frame_objects,frame_og):
    mask = np.zeros_like(frame_og)
    #cv2.drawContours(mask, large_contours, contourIdx=-1, color=(255,255,255), thickness=cv2.FILLED)
    for cnt in large_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        dot_center = (x + w // 2, y + h // 2)
        corners = (x, y, x + w, y + h)
        current_frame_objects.append(
            [x, y, w, h, dot_center, corners, frame_og[y : y + h, x : x + w],mask[y : y + h, x : x + w]]
        )
        cv2.rectangle(mask, (x, y), (x + w, y + h), (1, 1, 1), -1)
        
    return mask

def calc_avg_static_part(frame_og, frames_avgs):
    #avarge over static part of images
    teller = np.zeros_like(frame_og).astype('uint64')
    noemer = np.zeros_like(frame_og).astype('uint64')
    for masked_frame, reverse_mask in frames_avgs:
        teller += masked_frame
        noemer += reverse_mask
    frames_avg = teller//noemer
    frames_avgs.pop(0)
    return frames_avg.astype('uint8')


def ML_denoising_5_frames(frame_array):
    """
    BM4D denoising to a 5-frame array, channels separate

    """
    #frame_array_float = img_as_float(frame_array)

    num_frames, height, width, channels = frame_array.shape

    # Check if we have at least 5 frames (for sliding window)
    if num_frames < 5:
        raise ValueError("Expected at least 5 frames, but got fewer.")
    
    #print("start")

    #print(frame_array.min(), frame_array.max(), frame_array.dtype, frame_array.shape)    
    deno, basic, dtime = vnlb.denoise(frame_array, 20.0,verbose=False)
    #print("Denoise time", dtime)
    return deno  # Convert back to uint8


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
        
        
            
        
        #cv2.imshow("prev_frame before", prev_frame)
        #if len(track_objects) > window_size:  
        #    prev_frame_copy = median_frame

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
            #cv2.imshow("prev_frame before", prev_frame)
            #prev_frame_avg = median_frame
            track_objects.pop(0)
            #masked_moving = cv2.bitwise_and(prev_frame,mask)
            #inv_mask = (mask==255) * 255
            #for i in inv_mask:
            #    print(i)
            #masked_static = cv2.bitwise_and(prev_frame_avg,inv_mask.astype('uint8'))
            #r = cv2.bitwise_or(masked_moving,masked_static)
            #cv2.imshow("avg_frame with bm", avg_frame)

        if start_up:
            store_denoised_frames.append(avg_frame)
        #cv2.imshow("prev_frame after", prev_frame)
        #cv2.waitKey(0)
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
    
