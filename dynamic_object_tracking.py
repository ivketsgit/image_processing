import cv2
import numpy as np
from collections import defaultdict
import time

from add_noise_to_video import add_noise_to_video
from median_background import median_background_estimation
from clusters import link_clusters, denoise_clusters
from denoise_techniques import calc_avg_static_part, calc_median_static_part
from mask_and_squars import merge_kernels_function, calc_mask, calc_squars_around_moving_parts, calc_frames_avgs_element
from psnr_and_display import calc_psnr, display, load_ref_and_noisy_frames
from test_video import test_video
from test_images import test_image
from opencv import multiple_wtfdn_uint8
from skimage import img_as_float, img_as_ubyte
import bm4d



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
    elif background_denoise == 3:
        avg_frame = multiple_wtfdn_uint8(frame_og, 2, 36)
    return avg_frame


def frame_differencing(window_size=5, avg_size=10, ealry_stop_step=10, merge_kernels=True, add_background_of_bm4d=False, background_denoise=1,moving_part_denoise=0,mask_over_moving_part_is_square=False, fill_subvideos=True, sigma=5):

    cap = cv2.VideoCapture("videos/test.avi")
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
            clusters = link_clusters(linked_with, track_objects)
            denoise_clusters(clusters, track_objects,moving_part_denoise,fill_subvideos,frame_og, sigma)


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
        i += 1
    cap.release()
    cv2.destroyAllWindows()

    return store_denoised_frames
def make_other_noisy_video(store_noisy_frames):

    
    height = store_noisy_frames.shape[1]
    width = store_noisy_frames.shape[2]

    fps = 10
    output_file = 'videos/test.avi'
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # You can use other codecs like 'MJPG', 'MP4V', etc.
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    # Write frames to the video
    for frame in store_noisy_frames:
        out.write(frame)  # Merge required for grayscale frames to match expected input format

    # Release the video writer
    out.release()
    return store_noisy_frames

def run_back_avg___moving_wavelt(sigma):
    input_video = "videos/vtest.avi"  # Original video path
    noisy_video = "videos/test.avi"  # Path to save the noisy video

    #add_noise_to_video(
    #    input_video, noisy_video, mean=0, var=0.02
    #)
    #img1 = cv2.imread('videos/vtest.avi')
    
    store_ref_frames, store_noisy_frames = load_ref_and_noisy_frames(input_video, noisy_video)

    img1 = np.stack(store_ref_frames)
    
    img_orig = img1
    
    #store_noisy_frames = np.array(np.clip(np.array(img_orig + (np.random.normal(0, 5, np.shape(img_orig))), dtype=np.int16), 0, 255),dtype=np.uint8)
    
    store_noisy_frames = np.array(np.clip(np.array(img_orig + (np.random.normal(0, sigma, np.shape(img_orig))), dtype=np.int16), 0, 255),dtype=np.uint8)

    make_other_noisy_video(store_noisy_frames)

    # Process the noisy video with the denoising pipeline
    setting = {"window_size":5, 
               "avg_size":20, 
               "ealry_stop_step":30, 
               "merge_kernels":True, 
               "add_background_of_bm4d":False, 
               "background_denoise":0,
               "moving_part_denoise":4,
               "mask_over_moving_part_is_square":False,
               "fill_subvideos":True,
               "sigma":sigma}
    t1 = time.time()
    store_denoised_frames = frame_differencing(**setting)
    t2 = time.time()
    print("time = ", t2 - t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    np.save('back_avg___moving_wavelt.npy', store_denoised_frames)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)

def run_bm4d_on_frames(store_ref_frames, store_noisy_frames):
    t1 = time.time()
    frame_array_float = img_as_float(np.stack(store_noisy_frames))
    frame_array_float = frame_array_float[:30]

    print(frame_array_float.shape)
    red_channel = frame_array_float[..., 0]  # Red channel
    green_channel = frame_array_float[..., 1]  # Green channel
    blue_channel = frame_array_float[..., 2]  # Blue channel
    print(frame_array_float.shape)
    try:
        transposed_array_red = np.transpose(red_channel, (1, 2, 0))
        transposed_array_green = np.transpose(green_channel, (1, 2, 0))
        transposed_array_blue = np.transpose(blue_channel, (1, 2, 0))

        #frame_array_float = np.moveaxis(frame_array_float, -1, 0) #  np.transpose(frame_array_float, (1, 2, 0, 3))

        sigma = 13/255
        #denoised_volume = bm4d.bm4d_multichannel(frame_array_float, sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)
        red_denoised = bm4d.bm4d(transposed_array_red,  sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)
        green_denoised = bm4d.bm4d(transposed_array_green,  sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)
        blue_denoised = bm4d.bm4d(transposed_array_blue,  sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)


        #denoised_volume = np.transpose(denoised_volume, (2, 0, 1, 3))
        red_denoised = np.transpose(red_denoised, (2, 0, 1))
        green_denoised = np.transpose(green_denoised, (2, 0, 1))
        blue_denoised = np.transpose(blue_denoised, (2, 0, 1))
    except Exception as e:
        raise RuntimeError(f"BM4D failed with error: {e}")
    denoised_volume = np.stack(
        [red_denoised, green_denoised, blue_denoised], axis=-1
    )
    denoised_volume = img_as_ubyte(np.clip(denoised_volume, 0, 1))
    
    t2 = time.time()
    print(t2-t1)

    print("psnr denoised")
    calc_psnr(store_ref_frames, denoised_volume, offset=0)
    #display(store_ref_frames, denoised_volume, store_noisy_frames, setting)

    np.save('run_bm4d_on_frames.npy',denoised_volume)
    
    setting = {"none":0}
    display(store_ref_frames, denoised_volume, store_noisy_frames, setting, offset=0)

def load_and_show_images():
    array = np.load("back_avg___moving_bm3d.npy")
    frame = array[5]
    cv2.imshow("back_avg___moving_bm3d", frame)
    cv2.waitKey(0)  # Wait for a key press to close the window
    cv2.destroyAllWindows()
    

    array = np.load("back_avg___moving_wavelt.npy")
    frame_ = array[5]
    cv2.imshow("back_avg___moving_wavelt", frame_)
    cv2.waitKey(0)  # Wait for a key press to close the window
    cv2.destroyAllWindows()

    print(np.sum(frame - frame_))


    
    array = np.load("run_bm4d_on_frames.npy")
    frame = array[5+4]
    cv2.imshow("run_bm4d_on_frames", frame)
    cv2.waitKey(0)  # Wait for a key press to close the window
    cv2.destroyAllWindows()


    array = np.load("data_video/bm3d_image.npy")
    frame = array[5+4]
    cv2.imshow("data_video/bm3d_image", frame)
    cv2.waitKey(0)  # Wait for a key press to close the window
    cv2.destroyAllWindows()




def run_back_avg___moving_bm3d(sigma):
    input_video = "videos/vtest.avi"  # Original video path
    noisy_video = "videos/test.avi"  # Path to save the noisy video

    #add_noise_to_video(
    #    input_video, noisy_video, mean=0, var=0.02
    #)
    #img1 = cv2.imread('videos/vtest.avi')
    
    store_ref_frames, store_noisy_frames = load_ref_and_noisy_frames(input_video, noisy_video)

    img1 = np.stack(store_ref_frames)
    
    img_orig = img1
    store_noisy_frames = np.array(np.clip(np.array(img_orig + (np.random.normal(0, sigma, np.shape(img_orig))), dtype=np.int16), 0, 255),dtype=np.uint8)

    #make_other_noisy_video(store_noisy_frames)

    # Process the noisy video with the denoising pipeline

    setting = {"window_size":5, 
               "avg_size":20, 
               "ealry_stop_step":30, 
               "merge_kernels":True, 
               "add_background_of_bm4d":False, 
               "background_denoise":0,
               "moving_part_denoise":0,
               "mask_over_moving_part_is_square":False,
               "fill_subvideos":True,
               "sigma":sigma}
    t1 = time.time()
    store_denoised_frames = frame_differencing(**setting)
    t2 = time.time()
    print("time = ", t2 - t1)
    calc_psnr(store_ref_frames, store_denoised_frames)

    
    np.save('back_avg___moving_bm3d.npy', store_denoised_frames)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)

if __name__ == "__main__":
    input_video = "videos/vtest.avi"  # Original video patha
    noisy_video = "videos/test.avi"  # Path to save the noisy video

    #add_noise_to_video(
    #    input_video, noisy_video, mean=0, var=0.02
    #)

    store_ref_frames, store_noisy_frames = load_ref_and_noisy_frames(input_video, noisy_video)

    img1 = cv2.imread('videos/vtest.avi')
    
    
    sigma = 13
    img1 = np.stack(store_ref_frames)
    
    img_orig = img1
    store_noisy_frames = np.array(np.clip(np.array(img_orig + (np.random.normal(0, sigma, np.shape(img_orig))), dtype=np.int16), 0, 255),dtype=np.uint8)
    make_other_noisy_video(store_noisy_frames)

    
    test_image(sigma)
    test_video(store_ref_frames, store_noisy_frames, sigma) # press a and e to move through video, press q to exit, window might freeze and that is normal
    run_back_avg___moving_wavelt(sigma) #run on 30 frames
    run_back_avg___moving_bm3d(sigma) #run on 30 frames
    run_bm4d_on_frames(store_ref_frames, store_noisy_frames) #run on 30 frames

    #load_and_show_images()

    
    # Open the video
    """
    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        print("Error: Cannot open video file.")
    else:
        # Get the total frame count
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Total number of frames in the video: {frame_count}")

    # Release the video capture object
    cap.release()
    """

    """
    img1 = cv2.imread('videos/vtest.avi')
    
    

    img1 = np.stack(store_ref_frames)
    
    img_orig = img1
    store_noisy_frames = np.array(np.clip(np.array(img_orig + (np.random.normal(0, 5, np.shape(img_orig))), dtype=np.int16), 0, 255),dtype=np.uint8)

    """
    """
    loaded_array = np.load('combined_array.npy')
    i = 0
    print(loaded_array.dtype)
    print(np.sum(loaded_array))
    for loaded_arra in loaded_array:
        cv2.imshow("loaded_arra",loaded_arra)
        cv2.waitKey(0)
        print(i)
        i += 1
        
    """
    """
    #test(store_ref_frames, store_noisy_frames)
    t1 = time.time()
    frame_array_float = img_as_float(np.stack(store_noisy_frames))
    frame_array_float = frame_array_float[:10]

    print(frame_array_float.shape)
    red_channel = frame_array_float[..., 0]  # Red channel
    green_channel = frame_array_float[..., 1]  # Green channel
    blue_channel = frame_array_float[..., 2]  # Blue channel
    print(frame_array_float.shape)
    try:
        transposed_array_red = np.transpose(red_channel, (1, 2, 0))
        transposed_array_green = np.transpose(green_channel, (1, 2, 0))
        transposed_array_blue = np.transpose(blue_channel, (1, 2, 0))

        #frame_array_float = np.moveaxis(frame_array_float, -1, 0) #  np.transpose(frame_array_float, (1, 2, 0, 3))

        sigma = 0.2
        #denoised_volume = bm4d.bm4d_multichannel(frame_array_float, sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)
        red_denoised = bm4d.bm4d(transposed_array_red,  sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)
        green_denoised = bm4d.bm4d(transposed_array_green,  sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)
        blue_denoised = bm4d.bm4d(transposed_array_blue,  sigma, stage_arg=bm4d.BM4DStages.ALL_STAGES)


        #denoised_volume = np.transpose(denoised_volume, (2, 0, 1, 3))
        red_denoised = np.transpose(red_denoised, (2, 0, 1))
        green_denoised = np.transpose(green_denoised, (2, 0, 1))
        blue_denoised = np.transpose(blue_denoised, (2, 0, 1))
    except Exception as e:
        raise RuntimeError(f"BM4D failed with error: {e}")
    denoised_volume = np.stack(
        [red_denoised, green_denoised, blue_denoised], axis=-1
    )
    denoised_volume = img_as_ubyte(np.clip(denoised_volume, 0, 1))
    
    t2 = time.time()
    print(t2-t1)


    
    #denoised_volume = np.load('combined_array.npy')
    #denoised_volume = np.load('combined_array.npy')
    print("psnr denoised")
    calc_psnr(store_ref_frames, denoised_volume)
    #display(store_ref_frames, denoised_volume, store_noisy_frames, setting)

    #np.save('combined_array.npy',denoised_volume)
    
    setting = {"none":0}
    print("psnr noise")
    calc_psnr(store_ref_frames, store_noisy_frames,offset=0)
    display(store_ref_frames, denoised_volume, store_noisy_frames, setting, offset=0)
    """
    """
    setting = {"none":0}
    denoised_volume = np.load('data_video/blured.npy')
    frames = []
    
    import imageio.v3 as iio
    import matplotlib.pyplot as plt
    for i in range(denoised_volume.shape[0]):  # Assuming slices are along the z-axis
        frames.append(denoised_volume[i, :, :])

    # Save the frames as a GIF
    output_gif_path = 'denoised_volume.gif'
    iio.imwrite(output_gif_path, frames, duration=0.1)  # Adjust duration for frame rate
    
    calc_psnr(store_ref_frames, denoised_volume,offset=0)
    calc_psnr(store_ref_frames, store_noisy_frames,offset=0)
    display(store_ref_frames, denoised_volume, store_noisy_frames, setting, offset=0)
    """
    
    

    # setting = {"window_size":5, 
    #            "avg_size":40, 
    #            "ealry_stop_step":60, 
    #            "merge_kernels":True, 
    #            "add_background_of_bm4d":False, 
    #            "background_denoise":1,
    #            "moving_part_denoise":0,
    #            "mask_over_moving_part_is_square":False,
    #            "fill_subvideos":False}
    # store_denoised_frames = frame_differencing(**setting)
    # calc_psnr(store_ref_frames, store_denoised_frames)
    
    # np.save('combined_array.npy median 40', store_denoised_frames)
    # display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)

    # setting = {"window_size":5, 
    #            "avg_size":20, 
    #            "ealry_stop_step":60, 
    #            "merge_kernels":True, 
    #            "add_background_of_bm4d":False, 
    #            "background_denoise":2,
    #            "moving_part_denoise":0,
    #            "mask_over_moving_part_is_square":False,
    #            "fill_subvideos":False}
    # store_denoised_frames = frame_differencing(**setting)
    # calc_psnr(store_ref_frames, store_denoised_frames)
    
    # display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    """
    setting = {"window_size":5, 
               "avg_size":20, 
               "ealry_stop_step":10, 
               "merge_kernels":True, 
               "add_background_of_bm4d":False, 
               "background_denoise":0,
               "moving_part_denoise":4,
               "mask_over_moving_part_is_square":False,
               "fill_subvideos":False}
    store_denoised_frames = frame_differencing(**setting)
    calc_psnr(store_ref_frames, store_denoised_frames)
    
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    """