import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from enum import Enum
import optuna
import h5py
from numpy.lib.stride_tricks import sliding_window_view


file = h5py.File('../data/assignmentImageDenoising_chestCT.mat', 'r')
data = np.array(file['imageChestCT'])

plt.imshow(data, cmap='gray')
# plt.title("Original Image")
plt.axis('off')
plt.savefig('original_image.png')