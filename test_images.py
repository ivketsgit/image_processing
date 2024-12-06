import cv2, time
import numpy as np
from opencv import multiple_wtfdn, bm3d_denoise_rgb, PSNR, get_variable_names
from skimage.util import random_noise


def test(sigma):
    img1 = cv2.imread('test_images/lenna.png')
    img_orig = img1
    #frame_normalized = img_orig / 255.0
    imgtf = np.clip(np.array(img_orig + (np.random.normal(0, sigma, np.shape(img_orig))), dtype=np.int16), 0, 255)
    #noisy_frame = random_noise(frame_normalized, mode="gaussian", mean=0, var=sigma)

    #imgtf = np.clip(noisy_frame * 255, 0, 255).astype(np.uint8)

    T = 3*sigma

    t1 = time.time()
    softrec = multiple_wtfdn(imgtf, 3, T, 0)
    t2 = time.time()
    hardrec = multiple_wtfdn(imgtf, 3, T, 1)
    t3 = time.time()
    combrec = multiple_wtfdn(imgtf, 3, T, 2)
    t4 = time.time()
    bm3d_image = bm3d_denoise_rgb(imgtf, sigma)
    t5 = time.time()
    blured = cv2.GaussianBlur(imgtf, (5,5) , sigmaX=0)
    t6 = time.time()


    # print(np.all(imgtf == imgrec2))
    print(PSNR(img_orig, imgtf))
    print("Soft ", PSNR(img_orig, softrec), t2-t1)
    print("Hard ", PSNR(img_orig, hardrec), t3-t2)
    print("Comb ", PSNR(img_orig, combrec), t4-t3)
    print("bm3d ", PSNR(img_orig, bm3d_image), t5-t4)
    print("blur ", PSNR(img_orig, blured), t6-t5)


    Shrink_factor = 3
    imgs = [imgtf, softrec, hardrec, combrec, bm3d_image, blured]
    imgs_name = ["imgtf", "softrec", "hardrec", "combrec", "bm3d_image", "blured"]
    for i in range(len(imgs)):
        name = str(imgs_name[i])
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(name, int((i%2)*1920/Shrink_factor), int((i//2)*1080/Shrink_factor))
        cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
        cv2.imshow(name, np.array(imgs[i], dtype=np.uint8))     # for reference, it will cut off negative values

        cv2.imwrite("data/" + name + "_" + str(sigma) + ".png", np.array(imgs[i], dtype=np.uint8))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

test(10)
test(25)
test(50)