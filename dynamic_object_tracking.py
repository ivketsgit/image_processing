import cv2
import numpy as np
from collections import defaultdict
from skimage import img_as_float, img_as_ubyte
from skimage.util import random_noise
import bm4d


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
    print(f"Input frame array shape: {frame_array.shape}")

    # Check if we have at least 5 frames (for sliding window)
    if num_frames < 5:
        raise ValueError("Expected at least 5 frames, but got fewer.")

    # Split the frame array into individual channels
    red_channel = frame_array_float[..., 0]  # Red channel
    green_channel = frame_array_float[..., 1]  # Green channel
    blue_channel = frame_array_float[..., 2]  # Blue channel
    
    # Apply BM4D denoising to each channel independently
    print("frame_array_float.shape = ", frame_array_float.shape)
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
    
    print("blue_denoised.shape = ", blue_denoised.shape)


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


def frame_differencing(preprocessing=True, window_size=5, merge_kernels=True):
    cap = cv2.VideoCapture("videos/noisy_vtest.avi")
    median_frame = median_background_estimation(cap)
    gray_median_frame = cv2.cvtColor(median_frame, cv2.COLOR_BGR2GRAY)

    ret = True
    iterator = 0
    track_objects = []  # Sliding window
    # original_frames = []  # Store original frames
    linked_with = defaultdict(list)
    prev_frame = gray_median_frame.copy()
    frame_og = gray_median_frame.copy()
    while ret:
        if len(track_objects) == window_size:
            # Perform analysis only when the sliding window is full
            linked_with.clear()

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
            clusters = []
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

            i=0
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
                array = np.zeros(
                    (len(track_objects), size_y, size_x, 3), dtype=np.uint8
                )
                masks = np.zeros(
                    (len(track_objects), size_y, size_x), dtype=np.uint8
                )

                for frame_idx, obj_idx in cluster:
                    x, y, w, h = track_objects[frame_idx][obj_idx][:4]
                    """
                    array[
                        frame_idx,
                        y - corners[1] : y + h - corners[1],
                        x - corners[0] : x + w - corners[0],
                    ] = track_objects[frame_idx][obj_idx][6]
                    masks[
                        frame_idx,
                        y - corners[1] : y + h - corners[1],
                        x - corners[0] : x + w - corners[0],
                    ] = track_objects[frame_idx][obj_idx][7]
                    """
                    target_region = array[
                        frame_idx,
                        y - corners[1] : y + h - corners[1],
                        x - corners[0] : x + w - corners[0],
                    ]
                    object_region = track_objects[frame_idx][obj_idx][6]  # This is assumed to be the region of the object (shape: h, w, 3)

                    # Resize the object region to match the target region size
                    object_region_resized = cv2.resize(
                        object_region, (target_region.shape[1], target_region.shape[0])
                    )

                    # Now we can safely assign the resized object region to the target region
                    target_region[:] = object_region_resized

                # Apply BM4D denoising to the 5-frame array (volume)
                
                #cv2.imshow("denoised_array pre", array[0])
                #print("array.shape = ", array.shape)
                denoised_array = apply_bm4d_denoising_5_frames(array)
                #cv2.imshow("denoised_array post", denoised_array[0])
                #print("denoised_array.shape = ", denoised_array.shape)
                #cv2.waitKey(0)

                # Place denoised objects back on the frame
                for frame_idx, obj_idx in cluster:
                    x, y, w, h = track_objects[frame_idx][obj_idx][:4]
                    print(w, h, frame_idx, obj_idx)
                    track_objects[frame_idx][obj_idx][6] = denoised_array[
                        frame_idx, y - corners[1]:y + h - corners[1], x - corners[0] : x + w - corners[0], :
                    ]

                np.savez("vbm4d_subvideos/"  + str(i), array=array)
                np.savez("vbm4d_subvideos/"  + str(i) + " mask", array=masks)
                
                """
                cv2.imshow("frame 0 " + str(i), array[0])
                cv2.imshow("frame 1 " + str(i), array[1])
                cv2.imshow("frame 2 " + str(i), array[2])
                cv2.imshow("frame 3 " + str(i), array[3])
                cv2.imshow("frame 4 " + str(i), array[4])


                cv2.moveWindow("frame 0 " + str(i), 250 * i, 0)
                cv2.moveWindow("frame 1 " + str(i), 250 * i, 150)
                cv2.moveWindow("frame 2 " + str(i), 250 * i, 300)
                cv2.moveWindow("frame 3 " + str(i), 250 * i, 450)
                cv2.moveWindow("frame 4 " + str(i), 250 * i, 600)
                """
                i += 1

            # Visualization or further processing can be done here
        prev_frame = frame_og
        ret, frame_og = cap.read()

        if not ret:
            break

        frame = cv2.cvtColor(frame_og, cv2.COLOR_BGR2GRAY)
        if preprocessing:
            frame = cv2.GaussianBlur(frame, (5, 5), 0)

        dframe = cv2.absdiff(frame, gray_median_frame)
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
            kernel_dilate = np.ones((15, 15), np.uint8)
            mask_dilated = cv2.dilate(mask, kernel_dilate)
            kernel_erode = np.ones((12, 12), np.uint8)
            mask_reduced = cv2.erode(mask_dilated, kernel_erode)

            #create contours around merged masks
            contours, _ = cv2.findContours(mask_reduced, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 50]
        mask = np.zeros_like(frame)
        cv2.drawContours(mask, large_contours, -1, 255, thickness=cv2.FILLED)
        #cv2.imshow("mask", mask)

        current_frame_objects = []
        for cnt in large_contours:
            x, y, w, h = cv2.boundingRect(cnt)
            dot_center = (x + w // 2, y + h // 2)
            corners = (x, y, x + w, y + h)
            current_frame_objects.append(
                [x, y, w, h, dot_center, corners, frame_og[y : y + h, x : x + w], mask[y : y + h, x : x + w]]
            )
            cv2.rectangle(frame_og, (x, y), (x + w, y + h), (0, 0, 255))

        
        cv2.imshow("prev_frame before", prev_frame)
        # cv2.rectangle(frame_og, (0, 0), (400, 300), (0, 0,))
        if len(track_objects) > 0:
            objects = track_objects[-1]
            print(track_objects)

            for obj in objects:
                x, y, w, h = obj[:4]
                rect = obj[6]
                print(x, y, w, h)

                if rect.shape[:2] != (h, w):
                    print("rect size ",rect.shape)
                    #rect = cv2.resize(rect, (w, h))
                    print("rect size ",rect.shape)
                
                prev_frame[y : y + h, x : x + w] = rect

        # Update the sliding window
        track_objects.append(current_frame_objects)
        if len(track_objects) > window_size:  
            track_objects.pop(0)

        cv2.imshow("prev_frame", prev_frame)
        cv2.waitKey(0)
        iterator += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # input_video = "videos/vtest.avi"  # Original video path
    # noisy_video = "videos/noisy_vtest.avi"  # Path to save the noisy video

    # add_noise_to_video(
    #     input_video, noisy_video, mean=0, var=0.02
    # )

    # Process the noisy video with the denoising pipeline
    frame_differencing()
