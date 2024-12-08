import numpy as np
import torch
import cv2

from denoise_techniques import apply_bm4d_denoising_5_frames, ML_denoising_5_frames
from opencv import multiple_wtfdn, multiple_wtfdn_uint8
from test_images import bm3d_denoise_rgb


def is_point_in_square(dot_center, corners):
    return (
        corners[0] <= dot_center[0] <= corners[2]
        and corners[1] <= dot_center[1] <= corners[3]
    )


def link_clusters(linked_with, track_objects):
    clusters = []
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
    return clusters

def denoise_clusters(clusters, track_objects, moving_part_denoise, fill_subvideos, frame_og, sigma):
    # Process clusters        
    for cluster in clusters:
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
        max_size_x = frame_og.shape[1]
        max_size_y = frame_og.shape[0]
        if size_x % 2 == 1:  
            size_x += 1   
            if corners[2] == max_size_x:
                corners[0] -= 1
            else:
                corners[2] += 1 
        if size_y % 2 == 1:  
            size_y += 1   
            if corners[3] == max_size_y:
                corners[1] -= 1
            else:
                corners[3] += 1   
        array = np.zeros(
            (len(track_objects), size_y, size_x, 3), dtype=np.uint8
        )
        #print("sum(array)" , sum([np.sum(mask) for mask in array]))
        
        if fill_subvideos:
            for frame_idx, obj_idx in cluster:
                array[frame_idx] = track_objects[frame_idx][obj_idx][8][corners[1]:corners[3],corners[0]:corners[2]]
        else:
            for frame_idx, obj_idx in cluster:
                x, y, w, h = track_objects[frame_idx][obj_idx][:4]
                array[
                            frame_idx,
                            y - corners[1] : y + h - corners[1],
                            x - corners[0] : x + w - corners[0],
                        ] = track_objects[frame_idx][obj_idx][6]

        T = 2*sigma
        if moving_part_denoise == 0:
            # Apply BM4D denoising to the 5-frame array (volume)
            denoised_array = apply_bm4d_denoising_5_frames(array, sigma/255)
        elif moving_part_denoise == 1:
            denoised_array = ML_denoising_5_frames(array)
            if isinstance(denoised_array, torch.Tensor):
                # Move to CPU if it's on GPU, then convert to NumPy
                denoised_array = denoised_array.cpu().numpy()
        elif moving_part_denoise == 2:
            denoised_array = np.zeros_like(array)
            for i, frame in enumerate(array):
                denoised_array[i] = multiple_wtfdn(frame, 3, T, 2)
        elif moving_part_denoise == 3:
            denoised_array = np.zeros_like(array)
            for i, frame in enumerate(array):
                denoised_array[i] = bm3d_denoise_rgb(frame, 10)
        elif moving_part_denoise == 4:
            denoised_array = np.zeros_like(array)
            for i, frame in enumerate(array):
                denoised_array[i] = multiple_wtfdn_uint8(frame, 3, T, 2)

        # Place denoised objects back on the frame
        for frame_idx, obj_idx in cluster:
            x, y, w, h = track_objects[frame_idx][obj_idx][:4]
            track_objects[frame_idx][obj_idx][6] = denoised_array[
                frame_idx, y - corners[1]:y + h - corners[1], x - corners[0] : x + w - corners[0], :
            ]
        
