import numpy as np
import bm4d
import vnlb
from skimage import img_as_float, img_as_ubyte

def apply_bm4d_denoising_5_frames(frame_array):
    """
    BM4D denoising to a 5-frame array, channels separate

    """
    frame_array_float = img_as_float(frame_array)

    num_frames, height, width, channels = frame_array.shape

    # Check if we have at least 5 frames (for sliding window)
    if num_frames < 5:
        raise ValueError("Expected at least 5 frames, but got fewer.")

    # Split the frame array into individual channels
    red_channel = frame_array_float[..., 0]  # Red channel
    green_channel = frame_array_float[..., 1]  # Green channel
    blue_channel = frame_array_float[..., 2]  # Blue channel
    
    # Apply BM4D denoising to each channel independently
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


def ML_denoising_5_frames(frame_array):
    """
    BM4D denoising to a 5-frame array, channels separate

    """
    #frame_array_float = img_as_float(frame_array)

    num_frames, height, width, channels = frame_array.shape

    # Check if we have at least 5 frames (for sliding window)
    if num_frames < 5:
        raise ValueError("Expected at least 5 frames, but got fewer.")
    
    #print("start")

    #print(frame_array.min(), frame_array.max(), frame_array.dtype, frame_array.shape)    
    deno, basic, dtime = vnlb.denoise(frame_array, 20.0,verbose=False)
    #print("Denoise time", dtime)
    return deno  # Convert back to uint8


def calc_avg_static_part(frame_og, frames_avgs, avg_size):
    #avarge over static part of images
    teller = np.zeros_like(frame_og).astype('uint64')
    noemer = np.zeros_like(frame_og).astype('uint64')
    for masked_frame, reverse_mask in frames_avgs:
        teller += masked_frame
        noemer += reverse_mask
    frames_avg = teller//noemer
    if len(frames_avgs) >= avg_size:
        frames_avgs.pop(0)
    return frames_avg.astype('uint8')