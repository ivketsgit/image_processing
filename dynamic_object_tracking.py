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
import cv2
import time 
import numpy as np
from psnr_and_display import display, calc_psnr
from opencv import multiple_wtfdn_uint8, multiple_wtfdn_HSV
from test_images import bm3d_denoise, wiener_filter_color
from skimage import img_as_float, img_as_ubyte

def type_dynoise(frame, type , sigma):
    T = 2*sigma
    if type == 0:
       ret = multiple_wtfdn_uint8(frame, 3, T, 0)
    elif type == 1:
       ret = multiple_wtfdn_uint8(frame, 3, T, 1)
    elif type == 2:
       ret = multiple_wtfdn_uint8(frame, 3, T, 2)
    elif type == 3:
       ret = bm3d_denoise(frame, sigma)
    elif type == 4:
       ret = cv2.GaussianBlur(frame, (5,5) , sigmaX=0)
    elif type == 5:
       ret = multiple_wtfdn_HSV(frame, 3, T, 0) 
    elif type == 6:
       ret = multiple_wtfdn_HSV(frame, 3, T, 1) 
    elif type == 7:
       ret = multiple_wtfdn_HSV(frame, 3, T, 2)
    return ret

def denoise_video(type = 0, sigma = 5):    
    cap = cv2.VideoCapture("videos/noisy_vtest.avi")
    store_ref_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        denoised = type_dynoise(frame, type, sigma).astype(np.uint8)
        store_ref_frames.append(denoised)
    cap.release()
    return store_ref_frames

def test():
    input_video = "videos/vtest.avi"  # Original video path
    noisy_video = "videos/noisy_vtest.avi"  # Path to save the noisy video
    

    names = ["softrec.npy", "hardrec.npy", "combrec.npy", "blured.npy", "softrec_hsv.npy", "hardrec_hsv.npy", "combrec_hsv.npy", "bm3d_image.npy"]
    i = 0
    dir = "data_video/"

    store_ref_frames, store_noisy_frames = load_ref_and_noisy_frames(input_video, noisy_video)
    setting = {"type":0, "sigma":13}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1

    setting = {"type":1, "sigma":13}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1

    setting = {"type":2, "sigma":13}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1


    setting = {"type":4, "sigma":13}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1

    setting = {"type":5, "sigma":13}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1

    setting = {"type":6, "sigma":13}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1

    setting = {"type":7, "sigma":13}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1
    """
    i = 7
    setting = {"type":3, "sigma":13}
    t1 = time.time()
    print(names[i])
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames)
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    np.save(dir + names[i], store_denoised_frames)
    i += 1
    """
    #display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)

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
from skimage import img_as_float, img_as_ubyte
import bm4d




if __name__ == "__main__":
    input_video = "videos/vtest.avi"  # Original video path
    noisy_video = "videos/noisy_vtest.avi"  # Path to save the noisy video

    add_noise_to_video(
        input_video, noisy_video, mean=0, var=0.02
    )
    
    

    store_ref_frames, store_noisy_frames = load_ref_and_noisy_frames(input_video, noisy_video)
    
    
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
    #test()
    """
    t1 = time.time()
    frame_array_float = img_as_float(np.stack(store_noisy_frames))

    print(frame_array_float.shape)
    red_channel = frame_array_float[..., 0]  # Red channel
    green_channel = frame_array_float[..., 1]  # Green channel
    blue_channel = frame_array_float[..., 2]  # Blue channel
    print(frame_array_float.shape)

    try:
        transposed_array_red = np.transpose(red_channel, (1, 2, 0))
        transposed_array_green = np.transpose(green_channel, (1, 2, 0))
        transposed_array_blue = np.transpose(blue_channel, (1, 2, 0))

        red_denoised = bm4d.bm4d(transposed_array_red, sigma_psd=0.05)
        green_denoised = bm4d.bm4d(transposed_array_green, sigma_psd=0.05)
        blue_denoised = bm4d.bm4d(transposed_array_blue, sigma_psd=0.05)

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
    denoised_volume = img_as_ubyte(np.clip(denoised_volume, 0, 1))
    t2 = time.time()
    print(t2-t1)



    
    #denoised_volume = np.load('combined_array.npy')
    calc_psnr(store_ref_frames, denoised_volume)
    #display(store_ref_frames, denoised_volume, store_noisy_frames, setting)

    np.save('combined_array.npy',denoised_volume)
    
    setting = {"none":0}
    denoised_volume = np.load('data_video/combrec.npy')
    calc_psnr(store_ref_frames, denoised_volume,offset=0)
    display(store_ref_frames, denoised_volume, store_noisy_frames, setting, offset=0)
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
    # Process the noisy video with the denoising pipeline
    setting = {"window_size":5, 
               "avg_size":20, 
               "ealry_stop_step":1000, 
               "merge_kernels":True, 
               "add_background_of_bm4d":False, 
               "background_denoise":0,
               "moving_part_denoise":4,
               "mask_over_moving_part_is_square":False,
               "fill_subvideos":True,
               "sigma":5}
    t1 = time.time()
    store_denoised_frames = frame_differencing(**setting)
    t2 = time.time()
    print("time = ", t2 - t1)
    calc_psnr(store_ref_frames, store_denoised_frames)

    
    # np.save('combined_array.npy avg 40', store_denoised_frames)
    # display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)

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
    
    setting = {"window_size":5, 
               "avg_size":20, 
               "ealry_stop_step":60, 
               "merge_kernels":True, 
               "add_background_of_bm4d":False, 
               "background_denoise":3,
               "moving_part_denoise":0,
               "mask_over_moving_part_is_square":False,
               "fill_subvideos":False}
    store_denoised_frames = frame_differencing(**setting)
    calc_psnr(store_ref_frames, store_denoised_frames)
    
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)
    