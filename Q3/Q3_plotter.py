import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from scipy.special import i0, i1
from enum import Enum
import h5py
from numpy.lib.stride_tricks import sliding_window_view


file = h5py.File('../data/assignmentImageDenoising_microscopy.mat', 'r')
noiseless_image = np.array(file['microscopyImageOrig']).transpose(1,2,0)
noisy_image = np.array(file['microscopyImageNoisyScale350sigma0point06']).transpose(1,2,0)

noisy_image = noisy_image/255
noiseless_image = noiseless_image/255

# print(noisy_image[1:100, 1:100, 0])
# print((noiseless_image[noisy_image != 0]/noisy_image[noisy_image != 0]).mean())

plt.imshow(noisy_image, cmap='jet', vmin=0, vmax=1)
plt.axis('off')
plt.savefig("noisy_image.png", bbox_inches='tight', pad_inches=0)
plt.imshow(noiseless_image, cmap='jet', vmin=0, vmax=1)
# plt.title("Noiseless Image")
plt.axis('off')
plt.savefig("noiseless_image.png", bbox_inches='tight', pad_inches=0)