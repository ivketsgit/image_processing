import cv2, time
import numpy as np
from opencv import multiple_wtfdn_uint8, multiple_wtfdn_HSV, PSNR
from skimage.util import random_noise
import os
import bm3d

def bm3d_denoise(img, sigma):
    denoised_channels = []
    for i in range(img.shape[2]):  # Process each color channel separately
        denoised_channel = bm3d.bm3d(img[:, :, i], sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES)
        denoised_channels.append(denoised_channel)
    # Stack the denoised channels back together
    denoised_image = np.stack(denoised_channels, axis=-1)
    return denoised_image
def bm3d_denoise_rgb(img, sigma):
    denoised_channels = []
    for i in range(img.shape[2]):  # Process each color channel separately
        denoised_channel = bm3d.bm3d_rgb(img[:, :, i], sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES)
        denoised_channels.append(denoised_channel)
    # Stack the denoised channels back together
    denoised_image = np.stack(denoised_channels, axis=-1)
    return denoised_image


def test(sigma):
    img1 = cv2.imread('test_images/lenna.png')
    img_orig = img1
    #frame_normalized = img_orig / 255.0
    imgtf = np.array(np.clip(np.array(img_orig + (np.random.normal(0, sigma, np.shape(img_orig))), dtype=np.int16), 0, 255),dtype=np.uint8)
    #noisy_frame = random_noise(frame_normalized, mode="gaussian", mean=0, var=sigma)
    
    #imgtf = np.clip(noisy_frame * 255, 0, 255).astype(np.uint8)

    T = 2*sigma

    t1 = time.time()
    softrec = multiple_wtfdn_uint8(imgtf, 3, T, 0)
    t2 = time.time()
    hardrec = multiple_wtfdn_uint8(imgtf, 3, T, 1)
    t3 = time.time()
    combrec = multiple_wtfdn_uint8(imgtf, 3, T, 2)
    t4 = time.time()
    bm3d_image = bm3d_denoise(imgtf, sigma)
    t5 = time.time()
    blured = cv2.GaussianBlur(imgtf, (5,5) , sigmaX=0)
    t6 = time.time()
    softrec_hsv = multiple_wtfdn_HSV(imgtf, 3, T, 0)
    t7 = time.time()
    hardrec_hsv = multiple_wtfdn_HSV(imgtf, 3, T, 1)
    t8 = time.time()
    combrec_hsv = multiple_wtfdn_HSV(imgtf, 3, T, 2)
    t9 = time.time()


    # print(np.all(imgtf == imgrec2))
    print(PSNR(img_orig, imgtf))
    print("Soft ", PSNR(img_orig, softrec), t2-t1)
    print("Hard ", PSNR(img_orig, hardrec), t3-t2)
    print("Comb ", PSNR(img_orig, combrec), t4-t3)
    print("bm3d ", PSNR(img_orig, bm3d_image), t5-t4)
    print("blur ", PSNR(img_orig, blured), t6-t5)
    print("softrec_hsv ", PSNR(img_orig, softrec_hsv), t7-t6)
    print("hardrec_hsv ", PSNR(img_orig, hardrec_hsv), t8-t7)
    print("combrec_hsv ", PSNR(img_orig, combrec_hsv), t9-t8)


    Shrink_factor = 3
    imgs = [imgtf, softrec, hardrec, combrec, bm3d_image, blured, softrec_hsv, hardrec_hsv, combrec_hsv]
    imgs_name = ["imgtf", "softrec", "hardrec", "combrec", "bm3d_image", "blured", "softrec_hsv", "hardrec_hsv", "combrec_hsv"]
    directory = "data/"
    if not os.path.exists(directory):
        os.makedirs(directory)

    for i in range(len(imgs)):
        name = str(imgs_name[i])
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(name, int((i%3)*1920/Shrink_factor), int((i//3)*1080/Shrink_factor))
        cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
        cv2.imshow(name, np.array(imgs[i], dtype=np.uint8))     # for reference, it will cut off negative values

        cv2.imwrite(directory + name + "_" + str(sigma) + ".png", np.array(imgs[i], dtype=np.uint8))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# test(5) #reletive 0.02
# test(13) #reletive 0.05
# test(51) #reletive 0.2