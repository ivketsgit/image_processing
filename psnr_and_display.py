import cv2
import numpy as np

def calc_psnr(store_ref_frames, store_denoised_frames):
    print(len(store_ref_frames),len(store_denoised_frames))
    store_ref_frames = store_ref_frames[4:4+len(store_denoised_frames)]
    print(len(store_ref_frames),len(store_denoised_frames))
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
    i = 0
    for ref_frame, denoised_frame in zip(store_ref_frames, store_denoised_frames):
        mse += np.mean((ref_frame - denoised_frame) ** 2)
        i += 1
    if mse == 0:
        return float('inf')  # Return infinity if images are identical
    mse /= i
    # Maximum possible pixel value
    max_pixel = 255.0  # Adjust if using a different range
    psnr_total = 10 * np.log10((max_pixel ** 2) / mse)
    print("psnr_total = ",psnr_total)
    
def display(store_ref_frames, store_denoised_frames, store_noisy_frames):
    print(len(store_ref_frames),len(store_denoised_frames))
    store_ref_frames = store_ref_frames[4:4+len(store_denoised_frames)]
    store_noisy_frames = store_noisy_frames[4:4+len(store_denoised_frames)]
    frame_index = 0
    min_index = 0
    max_index = min(len(store_ref_frames),len(store_denoised_frames))-1
    while True:
        cv2.imshow("comb window", np.hstack((store_ref_frames[frame_index], store_noisy_frames[frame_index], store_denoised_frames[frame_index])))
        key = cv2.waitKey(0) & 0xFF  # Wait for a key press
        if key == ord('e') and frame_index < max_index:  # If 'a' key is pressed
            frame_index += 1
        elif key == ord('a') and frame_index > min_index:  # If 'e' key is pressed
            frame_index -= 1
        elif key == ord('q'):  # Exit the loop if 'q' is pressed
            break

def load_ref_and_noisy_frames(input_video, noisy_video):
    cap = cv2.VideoCapture(input_video)
    store_ref_frames = []
    while True:
        ret, frame_og = cap.read()
        if not ret:
            break
        store_ref_frames.append(frame_og)
    cap.release()
    
    

    cap = cv2.VideoCapture(noisy_video)
    store_noisy_frames = []
    while True:
        ret, frame_og = cap.read()
        if not ret:
            break
        store_noisy_frames.append(frame_og)
    cap.release()

    return store_ref_frames, store_noisy_frames