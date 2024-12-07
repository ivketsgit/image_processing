import matplotlib.pyplot as plt
import numpy as np
import scipy
import time
import pywt
import pywt.data
from opencv import wtf
import cv2


# Load image
img = cv2.imread('test_images/Lenna.png')
original = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Wavelet transform of image, and plot approximation and details
titles = ['Approximation', ' Horizontal detail',
          'Vertical detail', 'Diagonal detail']
t = time.time()
coeffs2 = pywt.dwt2(original, 'bior1.3')
print(time.time()-t)
t = time.time()
coeffs3 = wtf(original)
print(time.time()-t)

LL, (LH, HL, HH) = coeffs2
fig = plt.figure(figsize=(12, 3))
for i, a in enumerate([LL, LH, HL, HH]):
    ax = fig.add_subplot(1, 4, i + 1)
    ax.imshow(a, interpolation="nearest", cmap=plt.cm.gray)
    ax.set_title(titles[i], fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

fig.tight_layout()
plt.show()