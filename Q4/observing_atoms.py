import numpy as np
import sys
try:
    p = float(sys.argv[1])
except:
    p = 0.8

D_learned = np.load(f'dictionary_p{p}_lambda0.1.npz')['D']
# D_learned = np.load(f'dictionary_orig_lambda0.1.npz')['D']

def display(D_learned):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(8, 8, figsize=(8, 8))
    for i in range(8):
        for j in range(8):
            atom = D_learned[:, i*8 + j].reshape(8, 8)
            axes[i, j].imshow(atom, cmap='gray')
            axes[i, j].axis('off')
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    plt.savefig(f'dictionary_atoms_p{p}_lambda0.1.png', bbox_inches='tight', pad_inches=0)
    plt.close()


display(D_learned)
# print(D_learned.shape)