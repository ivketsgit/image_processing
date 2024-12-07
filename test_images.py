import cv2, time
import numpy as np
from opencv import multiple_wtfdn_uint8, multiple_wtfdn_HSV, PSNR
from skimage.util import random_noise
import os
import bm3d
from scipy.fft import fft2, ifft2, fftshift, ifftshift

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

def wiener_filter_color(image, sigma):
    """
    Perform Wiener filtering for color image denoising.
    
    :param image: Input noisy color image (numpy array of shape n x m x 3)
    :param sigma: Standard deviation of the Gaussian noise
    :return: Denoised color image
    """
    # Split the noisy color image into its RGB channels
    b, g, r = cv2.split(image)
    
    # Apply Wiener filter to each channel separately
    denoised_b = wiener_filter_single_channel(b, sigma)
    denoised_g = wiener_filter_single_channel(g, sigma)
    denoised_r = wiener_filter_single_channel(r, sigma)
    
    # Merge the denoised channels back together
    denoised_image = cv2.merge([denoised_b, denoised_g, denoised_r])
    
    return denoised_image

def wiener_filter_single_channel(channel, sigma):
    """
    Apply Wiener filtering to a single image channel (grayscale).
    
    :param channel: Input noisy image channel (numpy array)
    :param sigma: Standard deviation of the Gaussian noise
    :return: Denoised image channel
    """
    # Compute the 2D Fourier Transform of the noisy channel
    F_channel = fft2(channel)
    
    # Shift the zero frequency component to the center
    F_channel_shifted = fftshift(F_channel)
    
    # Compute the power spectrum of the noisy channel
    power_spectrum = np.abs(F_channel_shifted) ** 2
    
    # Estimate the noise power (assuming Gaussian noise with standard deviation sigma)
    noise_power_estimate = sigma ** 2
    
    # Wiener filter in the frequency domain
    H = power_spectrum / (power_spectrum + noise_power_estimate)
    
    # Apply Wiener filter
    F_filtered = F_channel_shifted * H
    
    # Inverse Fourier transform to get the filtered image
    F_filtered_shifted = ifftshift(F_filtered)
    filtered_channel = np.abs(ifft2(F_filtered_shifted))
    
    # Convert filtered channel to uint8 for display (optional)
    filtered_channel = np.uint8(np.clip(filtered_channel, 0, 255))
    
    return filtered_channel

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
    wiener = wiener_filter_color(imgtf, sigma)
    t10 = time.time()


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
    print("wiener ", PSNR(img_orig, wiener), t10-t9)


    Shrink_factor = 3
    imgs = [imgtf, softrec, hardrec, combrec, bm3d_image, blured, softrec_hsv, hardrec_hsv, combrec_hsv, wiener]
    imgs_name = ["imgtf", "softrec", "hardrec", "combrec", "bm3d_image", "blured", "softrec_hsv", "hardrec_hsv", "combrec_hsv", "wiener"]
    directory = "data/"
    if not os.path.exists(directory):
        os.makedirs(directory)

    for i in range(len(imgs)):
        name = str(imgs_name[i])
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(name, int((i%4)*1920/Shrink_factor), int((i//4)*1080/Shrink_factor))
        cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
        cv2.imshow(name, np.array(imgs[i], dtype=np.uint8))     # for reference, it will cut off negative values

        cv2.imwrite(directory + name + "_" + str(sigma) + ".png", np.array(imgs[i], dtype=np.uint8))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

<<<<<<< HEAD
# test(5) #reletive 0.02
# test(13) #reletive 0.05
# test(51) #reletive 0.2
=======

if __name__ == "__main__":
    test(5) #reletive 0.02
    test(13) #reletive 0.05
    test(51) #reletive 0.2
>>>>>>> 27b7eb9fed42e478a388741b6c0d06d8faf5f9fe
