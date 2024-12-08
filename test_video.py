import cv2
import time 
import numpy as np
from psnr_and_display import display, calc_psnr, load_ref_and_noisy_frames
from opencv import multiple_wtfdn_uint8, multiple_wtfdn_HSV
from test_images import bm3d_denoise, wiener_filter_color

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
    cap = cv2.VideoCapture("videos/test.avi")
    store_ref_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        denoised = type_dynoise(frame, type, sigma)
        store_ref_frames.append(denoised)
    cap.release()
    return store_ref_frames

def denoise_video_early_stop(type = 0, sigma = 5):    
    cap = cv2.VideoCapture("videos/test.avi")
    store_ref_frames = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret or i > 30:
            break
        denoised = type_dynoise(frame, type, sigma)
        store_ref_frames.append(denoised)
        i += 1
    cap.release()
    return store_ref_frames

def test_video(store_ref_frames, store_noisy_frames, sigma):
    input_video = "videos/vtest.avi"  # Original video path
    noisy_video = "videos/test.avi"  # Path to save the noisy video
    
    names = ["softrec.npy", "hardrec.npy", "combrec.npy", "blured.npy", "softrec_hsv.npy", "hardrec_hsv.npy", "combrec_hsv.npy", "bm3d_image.npy"]
    i = 0
    dir = "data_video/"

    store_ref_frames, store_noisy_frames = load_ref_and_noisy_frames(input_video, noisy_video)
    
    setting = {"type":0, "sigma":sigma}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames,offset=0)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting,offset=0)
    np.save(dir + names[i], store_denoised_frames)
    i += 1

    setting = {"type":1, "sigma":sigma}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames,offset=0)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting,offset=0)
    np.save(dir + names[i], store_noisy_frames)
    i += 1

    setting = {"type":2, "sigma":sigma}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames,offset=0)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting,offset=0)
    np.save(dir + names[i], store_noisy_frames)
    i += 1


    setting = {"type":4, "sigma":sigma}
    t1 = time.time()
    store_denoised_frames = denoise_video(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames,offset=0)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting,offset=0)
    np.save(dir + names[i], store_noisy_frames)
    i += 1
    
    i=7
    names = ["softrec.npy", "hardrec.npy", "combrec.npy", "blured.npy", "softrec_hsv.npy", "hardrec_hsv.npy", "combrec_hsv.npy", "bm3d_image.npy"]
    dir = "data_video/"
    setting = {"type":3, "sigma":sigma}
    t1 = time.time()
    store_denoised_frames = denoise_video_early_stop(**setting)
    t2 = time.time()
    print(names[i])
    print(t2-t1)
    calc_psnr(store_ref_frames, store_denoised_frames,offset=0)
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting,offset=0)
    np.save(dir + names[i], store_noisy_frames)
    i += 1
    
    display(store_ref_frames, store_denoised_frames, store_noisy_frames,setting)


if __name__ == "__main__":
    test_video()