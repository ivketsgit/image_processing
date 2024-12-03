import cv2
import numpy as np
from collections import defaultdict
from skimage import img_as_float, img_as_ubyte
import bm4d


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
    Applies BM4D denoising to a 5-frame volume.
    - frame_array: A 4D array (num_frames, height, width, channels).
    Returns the denoised volume as a 4D array.
    """
    frame_array_float = img_as_float(frame_array)
    denoised_volume = bm4d(frame_array_float, sigma_psd=0.1, stage_arg="all")

    return img_as_ubyte(np.clip(denoised_volume, 0, 1))


def frame_differencing(preprocessing=True, window_size=5):
    cap = cv2.VideoCapture("videos/vtest.avi")
    median_frame = median_background_estimation(cap)
    gray_median_frame = cv2.cvtColor(median_frame, cv2.COLOR_BGR2GRAY)

    ret = True
    iterator = 0
    track_objects = []  # Sliding window
    linked_with = defaultdict(list)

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
                    
                    frame = track_objects[frame_idx][obj_idx][6]
                    mask = track_objects[frame_idx][obj_idx][7]
                    array[
                        frame_idx,
                        y - corners[1] : y + h - corners[1],
                        x - corners[0] : x + w - corners[0],
                    ] = cv2.bitwise_and(frame, frame, mask=mask)
                    masks[
                        frame_idx,
                        y - corners[1] : y + h - corners[1],
                        x - corners[0] : x + w - corners[0],
                    ] = mask

                np.savez(str(i), array=array)
                np.savez(str(i) + " mask", array=masks)
                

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

                i += 1

            # Visualization or further processing can be done here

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
        large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 50]

        mask = np.zeros_like(frame)
        cv2.drawContours(mask, large_contours, -1, 255, thickness=cv2.FILLED)

        current_frame_objects = []
        for cnt in large_contours:
            x, y, w, h = cv2.boundingRect(cnt)
            dot_center = (x + w // 2, y + h // 2)
            corners = (x, y, x + w, y + h)
            current_frame_objects.append(
                [x, y, w, h, dot_center, corners, frame_og[y : y + h, x : x + w], mask[y : y + h, x : x + w]]
            )
            cv2.rectangle(frame_og, (x, y), (x + w, y + h), (0, 0, 255))

        # Update the sliding window
        track_objects.append(current_frame_objects)
        if len(track_objects) > window_size:
            track_objects.pop(0)

        cv2.imshow("frame_og", frame_og)
        cv2.waitKey(0)
        iterator += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    frame_differencing()
