import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

def get_variable_names(list):
    names = []
    for var in list:
        for name, value in locals().items():
            if id(value) == id(var):
                names.append(name)
    return names
    
def SNR(a1, a2):        #change to PSNR
    if np.shape(a1) != np.shape(a2):
        ValueError("verkeerde argumenten SNR")
    return np.sum((np.array(a1, dtype=np.float32)-np.array(a2, dtype=np.float32))**2)/(np.shape(a1)[0]*np.shape(a2)[1])

def PSNR(a1, a2):
    if np.shape(a1) != np.shape(a2):
        raise ValueError("Input images must have the same dimensions for PSNR calculation.")
    
    # Convert inputs to float32 to ensure numerical accuracy
    a1 = np.array(a1, dtype=np.float32)
    a2 = np.array(a2, dtype=np.float32)
    
    # Compute the Mean Squared Error (MSE)
    mse = np.mean((a1 - a2) ** 2)
    
    # If MSE is zero, the images are identical
    if mse == 0:
        return float('inf')  # Infinite PSNR
    
    # Compute the maximum pixel value
    max_pixel = 255.0  # Assuming 8-bit images; change if using a different range
    
    # Compute PSNR
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

def softthresholding(a, T): #soft thresholding
    return a - np.clip(a, -T, T)
def hardthresholding(a, T):
    b = np.copy(a)
    b[np.abs(b)<=T] = 0
    return b
def comb(x, threshold, max):
    scale = np.pi/2 * (np.abs(x)-threshold)/(max-threshold)
    soft = softthresholding(x, threshold) * np.cos(scale)**2
    hard = hardthresholding(x, threshold) * np.sin(scale)**2
    return soft + hard

def wtf(imgtf):
    L = imgtf[:,::2] + imgtf[:,1::2]        #0..2
    LL = (L[::2] + L[1::2])                     #0..4
    LH = (L[::2] - L[1::2])                     #-2..2
    H = imgtf[:,::2] - imgtf[:,1::2]        #-1..1
    HL = (H[::2] + H[1::2])                     #-2..2
    HH = (H[::2] - H[1::2])                     #-2..2
    return LL, LH, HL, HH

def iwtf(LL, LH, HL, HH):
    shape = np.shape(LL)
    if len(shape) == 2:
        Lrec = np.zeros([2*shape[0], shape[1]], dtype=np.int16)
        Lrec[::2] = (LL+LH)/2
        Lrec[1::2] = (LL-LH)/2

        Hrec = np.zeros([2*shape[0], shape[1]], dtype=np.int16)
        Hrec[::2] = (HL+HH)/2
        Hrec[1::2] = (HL-HH)/2

        imgrec = np.zeros([2*shape[0], 2*shape[1]], dtype=np.int16)
        imgrec[:,::2] = (Lrec+Hrec)/2
        imgrec[:,1::2] = (Lrec-Hrec)/2
    elif len(shape) == 3:
        Lrec = np.zeros([2*shape[0], shape[1], shape[2]], dtype=np.int16)
        Lrec[::2] = (LL+LH)/2
        Lrec[1::2] = (LL-LH)/2

        Hrec = np.zeros([2*shape[0], shape[1], shape[2]], dtype=np.int16)
        Hrec[::2] = (HL+HH)/2
        Hrec[1::2] = (HL-HH)/2

        imgrec = np.zeros([2*shape[0], 2*shape[1], shape[2]], dtype=np.int16)
        imgrec[:,::2] = (Lrec+Hrec)/2
        imgrec[:,1::2] = (Lrec-Hrec)/2
    
    return imgrec

def multiple_wtfdn(img, i, T, hard = 0, k = 0):
    if 2**32-1 < 4**k*256-1:
        ValueError("number representation error")
    img = np.array(img, dtype=np.int32)
    LL, LH, HL, HH = wtf(img)
    if hard == 0:
        LL, LHth, HLth, HHth = LL, softthresholding(LH, T), softthresholding(HL, T), softthresholding(HH, T)
    elif hard == 1:
        LL, LHth, HLth, HHth = LL, hardthresholding(LH, T), hardthresholding(HL, T), hardthresholding(HH, T)
    elif hard == 2:
        LL, LHth, HLth, HHth = LL, comb(LH, T, 2**(k+1)*256-1), comb(HL, T, 2**(k+1)*256-1), comb(HH, T, 2**(k+1)*256-1)
    if i>1:
        if np.shape(LL)[0]%2 == 1 or np.shape(LL)[1]%2 == 1:
            ValueError("stopped because shape is not even in each dim, i=", i)
        else:
            LL = multiple_wtfdn(LL, i-1, T, hard, k = k+1)
    return np.clip(iwtf(LL, LHth, HLth, HHth), 0, 4**k*256-1)

def multiple_wtfdn_uint8(img, i, T, hard = 0, k = 0):
    return np.array(multiple_wtfdn(img, i, T, hard, k), dtype = np.uint8)

def multiple_wtfdnwrap(img, i, T, hard = 0, k = 0):
    if 2**32-1 < 4**k*256-1:
        ValueError("number representation error")
    img = np.array(img, dtype=np.int32)
    LL, LH, HL, HH = wtf(img)
    if hard == 0:
        LL, LHth, HLth, HHth = LL, softthresholding(LH, T), softthresholding(HL, T), softthresholding(HH, T)
    elif hard == 1:
        LL, LHth, HLth, HHth = LL, hardthresholding(LH, T), hardthresholding(HL, T), hardthresholding(HH, T)
    elif hard == 2:
        LL, LHth, HLth, HHth = LL, comb(LH, T, 2**(k+1)*256-1), comb(HL, T, 2**(k+1)*256-1), comb(HH, T, 2**(k+1)*256-1)
    if i>1:
        if np.shape(LL)[0]%2 == 1 or np.shape(LL)[1]%2 == 1:
            ValueError("stopped because shape is not even in each dim, i=", i)
        else:
            LL = multiple_wtfdn(LL, i-1, T, hard, k = k+1)
    return iwtf(LL, LHth, HLth, HHth)%(4**k*256-1)

def multiple_wtfdn_uint8wrap(img, i, T, hard = 0, k = 0):
    return np.array(multiple_wtfdnwrap(img, i, T, hard, k), dtype = np.uint8)

def multiple_wtfdn_HSV(img, i, T, hard = 0, k = 0):
    img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL)
    img[:,:,0] = multiple_wtfdn_uint8wrap(img[:,:,0], i, T, 1, k)
    img[:,:,1] = multiple_wtfdn_uint8(img[:,:,1], i, T, hard, k)
    img[:,:,2] = multiple_wtfdn_uint8(img[:,:,2], i, T, hard, k)
    return cv2.cvtColor(img, cv2.COLOR_HSV2RGB_FULL)



def run():
    #img1 = cv2.imread('test_images/test_image.jpg')
    img1 = cv2.imread('test_images/test_image.jpg')
    Shrink_factor = 3.5
    # test = cv2.cvtColor(img1, cv2.COLOR_RGB2HSV_FULL)
    # print("SNR after converting to HSV and back:", SNR(img1, cv2.cvtColor(cv2.cvtColor(img1, cv2.COLOR_RGB2HSV_FULL), cv2.COLOR_HSV2RGB_FULL)))

    #img1 = cv2.imread('test_images/test_image.jpg')
    img1 = cv2.imread('test_images/Lenna.png')
    img1_HSV = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    Shrink_factor = 3.5
    test = cv2.cvtColor(img1, cv2.COLOR_RGB2HSV_FULL)
    print("SNR after converting to HSV and back:", SNR(img1, cv2.cvtColor(cv2.cvtColor(img1, cv2.COLOR_RGB2HSV_FULL), cv2.COLOR_HSV2RGB_FULL)))
    print(np.shape(test))
    print(np.min(test[0]), np.max(test[0]))
    print(np.min(test[1]), np.max(test[1]))
    print(np.min(test[2]), np.max(test[2]))

    # #show HSV
    # imgs = [img1, img1_HSV[:,:,0], img1_HSV[:,:,1], img1_HSV[:,:,2], img1_gray]
    # for i in range(len(imgs)):
    #     name = "w_"+str(i)
    #     cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    #     cv2.moveWindow(name, int((i%2)*1920/Shrink_factor), int((i//2)*1080/Shrink_factor))
    #     cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
    #     cv2.imshow(name, imgs[i])
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    img_orig = img1
    imgtf = np.array(np.clip(np.array(img_orig + (np.random.normal(0, int(0.05*255), np.shape(img_orig))), dtype=np.int16), 0, 255), dtype = np.uint8)
    # LL, LH, HL, HH = wtf(imgtf)

    # imgs = [LL, LH, HL, HH]
    # for i in range(len(imgs)):
    #     name = "w_"+str(i)
    #     cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    #     cv2.moveWindow(name, int((i%2)*1920/Shrink_factor), int((i//2)*1080/Shrink_factor))
    #     cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
    #     cv2.imshow(name, np.array(imgs[i], dtype=np.uint8))     # for reference, it will cut off negative values
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # minSNR = [0, 0]    #T, delta SNR
    # for T in range(0, 256):
    #     imgrec = multiple_wtfdn_uint8(imgtf, 3, T)
    #     deltaSNR = PSNR(img_orig, imgrec)-PSNR(img_orig, imgtf)
    #     if deltaSNR > minSNR[1]:
    #         minSNR[1] = deltaSNR
    #         minSNR[0] = T
    #         print(minSNR)

    T = 36
    print(T)

    t = time.time()
    softrec = multiple_wtfdn_uint8(imgtf, 2, T, 0)
    hardrec = multiple_wtfdn_uint8(imgtf, 2, T, 1)
    combrec = multiple_wtfdn_uint8(imgtf, 2, T, 2)

    print(time.time() -t)

    # print(np.all(imgtf == imgrec2))
    print(PSNR(img_orig, imgtf))
    print("Soft ", PSNR(img_orig, softrec))
    print("Hard ", PSNR(img_orig, hardrec))
    print("Comb ", PSNR(img_orig, combrec))

    Shrink_factor = 3
    imgs = [imgtf, softrec, hardrec, combrec]
    for i in range(len(imgs)):
        name = str(i)
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(name, int((i%2)*1920/Shrink_factor), int((i//2)*1080/Shrink_factor))
        cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
        cv2.imshow(name, np.array(imgs[i], dtype=np.uint8))     # for reference, it will cut off negative values
    cv2.waitKey(0)
    cv2.destroyAllWindows()


    # softrecHSV = multiple_wtfdn_HSV(imgtf, 2, T, 0)
    # hardrecHSV = multiple_wtfdn_HSV(imgtf, 2, T, 1)
    # combrecHSV = multiple_wtfdn_HSV(imgtf, 2, T, 2)

    # print(PSNR(img_orig, imgtf))
    # print("Soft HSV", PSNR(img_orig, softrecHSV))
    # print("Hard HSV", PSNR(img_orig, hardrecHSV))
    # print("Comb HSV", PSNR(img_orig, combrecHSV))

    # Shrink_factor = 3
    # imgs = [imgtf, softrecHSV, hardrecHSV, combrecHSV]
    # for i in range(len(imgs)):
    #     name = str(i)
    #     cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    #     cv2.moveWindow(name, int((i%2)*1920/Shrink_factor), int((i//2)*1080/Shrink_factor))
    #     cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
    #     cv2.imshow(name, np.array(imgs[i], dtype=np.uint8))     # for reference, it will cut off negative values
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # imgs = [img_orig, imgtf, softrec, softrecHSV]
    # for i in range(len(imgs)):
    #     name = str(i)
    #     cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    #     cv2.moveWindow(name, int((i%2)*1920/Shrink_factor), int((i//2)*1080/Shrink_factor))
    #     cv2.resizeWindow(name, int(1920/Shrink_factor), int(1080/Shrink_factor))
    #     cv2.imshow(name, np.array(imgs[i], dtype=np.uint8))     # for reference, it will cut off negative values
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()



    # cap = cv2.VideoCapture("videos/vtest.avi")
    # while True: 
    #     ret, frame = cap.read()
    #     frame = np.clip(np.array(frame + (np.random.normal(0, 20, np.shape(frame))), dtype=np.int16), 0, 255)
    #     cv2.imshow('denoised', np.array(multiple_wtfdn(frame, 3, 30, 2), dtype=np.uint8))
    #     cv2.imshow('orig', np.array(frame, dtype=np.uint8))
    #     cv2.waitKey(0)
    #     if cv2.waitKey(1) != -1:
    #         break
    # cap.release()
    # cv2.destroyAllWindows()





    # cap = cv2.VideoCapture(0) 
    # while True: 
    #     ret, frame = cap.read()
    #     frame = np.clip(np.array(frame + (np.random.normal(0, 10, np.shape(frame))), dtype=np.int16), 0, 255)
    #     cv2.imshow('denoised', np.array(multiple_wtfdn(frame, 3, 30, 2), dtype=np.uint8))
    #     cv2.imshow('orig', np.array(frame, dtype=np.uint8))
    #     if cv2.waitKey(1) != -1:
    #         break
    # cap.release()
    # cv2.destroyAllWindows()

    # cap = cv2.VideoCapture("videos/vtest.avi")
    # i = 0
    # while True: 
    #     ret, frame = cap.read()
    #     frame = np.clip(np.array(frame + (np.random.normal(0, 20, np.shape(frame))), dtype=np.int16), 0, 255)
    #     cv2.imshow('denoised', np.array(multiple_wtfdn(frame, 3, 30, 2), dtype=np.uint8))
    #     cv2.imshow('orig', np.array(frame, dtype=np.uint8))
    #     cv2.waitKey(0)
    #     if i == 10:
    #         break
    #     i += 1
    # cap.release()
    # cv2.destroyAllWindows()

if __name__ == "__main__":
    run()
