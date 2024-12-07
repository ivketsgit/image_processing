import cv2
import numpy as np
import json
import os

def calc_psnr(store_ref_frames, store_denoised_frames, offset=4):
    store_ref_frames = store_ref_frames[offset:offset+len(store_denoised_frames)]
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
    #print("psnr_per_frame = ",psnr_per_frame)
    print("avg psnr = ", sum(psnr_per_frame)/len(psnr_per_frame))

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

def get_unique_filename(base_name, extension):
    counter = 1
    filename = f"{counter}_{base_name}.{extension}"
    # Increment the counter until a unique filename is found
    while os.path.exists(filename):
        counter += 1
        filename = f"{counter}_{base_name}.{extension}"
    return filename

def get_unique_dir(dir):
    counter = 1
    dir_created = dir + str(counter)
    while os.path.exists(dir_created):
        counter += 1
        dir_created = dir + str(counter)
    os.mkdir(dir_created)
    return dir_created
    
def display(store_ref_frames, store_denoised_frames, store_noisy_frames, setting,offset = 4):
    store_ref_frames = store_ref_frames[offset:offset+len(store_denoised_frames)]
    store_noisy_frames = store_noisy_frames[offset:offset+len(store_denoised_frames)]
    frame_index = 0
    min_index = 0
    max_index = min(len(store_ref_frames),len(store_denoised_frames), len(store_noisy_frames))-1
    while True:
        cv2.imshow("comb window", np.hstack((store_ref_frames[frame_index], store_noisy_frames[frame_index], store_denoised_frames[frame_index])))
        key = cv2.waitKey(0) & 0xFF  # Wait for a key press
        if key == ord('e') and frame_index < max_index:  # If 'a' key is pressed
            frame_index += 1
        elif key == ord('a') and frame_index > min_index:  # If 'e' key is pressed
            frame_index -= 1
        elif key == ord('s'):  # Save the current frames if 's' is pressed
            dir = "saved_images/"
            ref_frame_path = f"ref_frame_{frame_index}.png"
            noisy_frame_path = f"noisy_frame_{frame_index}.png"
            denoised_frame_path = f"denoised_frame_{frame_index}.png"
            setting_path = f"setting.json"

            selected_dir = get_unique_dir(dir) + "/" 

            ref_frame_path = selected_dir + ref_frame_path
            noisy_frame_path = selected_dir + noisy_frame_path
            denoised_frame_path = selected_dir + denoised_frame_path
            setting_path = selected_dir + setting_path
            
            # Save each frame individually
            cv2.imwrite(ref_frame_path, store_ref_frames[frame_index])
            cv2.imwrite(noisy_frame_path, store_noisy_frames[frame_index])
            cv2.imwrite(denoised_frame_path, store_denoised_frames[frame_index])
            with open(setting_path, "w") as file:
                json.dump(setting, file)
        elif key == ord('q'):  # Exit the loop if 'q' is pressed
            cv2.destroyAllWindows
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


    print(len(store_ref_frames),len(store_denoised_frames))
    frame_index = 0
    min_index = 0
    # print(store_ref_frames)
    # print(store_denoised_frames)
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