from bm4d import bm4d
from skimage import img_as_float, img_as_ubyte
import numpy as np

def denoise_objects(objects):
    """
    Denoise a list of extracted object patches using BM4D.

    Parameters:
    - objects: List of object patches (numpy arrays).

    Returns:
    - List of denoised object patches.
    """
    denoised_objects = []
    for obj_patch in objects:
        # Convert patch to float for BM4D
        obj_patch_float = img_as_float(obj_patch)
        
        # Apply BM4D denoising
        denoised_patch = bm4d(obj_patch_float, sigma_psd=0.1)  # Adjust noise level
        
        # Convert back to uint8
        denoised_patch_uint8 = img_as_ubyte(np.clip(denoised_patch, 0, 1))
        
        denoised_objects.append(denoised_patch_uint8)
    return denoised_objects