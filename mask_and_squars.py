import cv2
import numpy as np

def merge_kernels_function(mask):
    kernel_dilate = np.ones((15, 15), np.uint8)
    mask_dilated = cv2.dilate(mask, kernel_dilate)
    kernel_erode = np.ones((15, 15), np.uint8)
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


def calc_squars_around_moving_parts(large_contours,frame_og, mask_over_moving_part_is_square):
    current_frame_objects = []
    mask = np.zeros_like(frame_og)
    if not mask_over_moving_part_is_square:
        cv2.drawContours(mask, large_contours, contourIdx=-1, color=(255,255,255), thickness=cv2.FILLED)
    for cnt in large_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        dot_center = (x + w // 2, y + h // 2)
        corners = (x, y, x + w, y + h)
        if mask_over_moving_part_is_square:
            cv2.rectangle(mask, (x + 1, y + 1), (x + w - 1, y + h - 1), (255,255,255), -1)
        current_frame_objects.append(
            [x, y, w, h, dot_center, corners, frame_og[y : y + h, x : x + w],mask[y : y + h, x : x + w],frame_og]
        )
        
    return current_frame_objects, mask

def calc_frames_avgs_element(mask, frame_og, frames_avgs):
    reverse_mask = mask == 0
    masked_frame = frame_og * reverse_mask

    frames_avgs.append([masked_frame, reverse_mask])


