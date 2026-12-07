import os

import matplotlib.pyplot as plt
import skimage
import shutil

import numpy as np
from pathlib import Path



class AFs:
    def relu(x):
        return np.maximum(0,x)

    # sigmoid
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
        # if(x>0):
        #     return 1 / (1 + np.exp(-x))
        # else:
        #     exp_x = np.exp(x)
        #     return exp_x / (1 + exp_x)

    # tanh
    def tanh(x):
        exp_x = np.exp(x)
        exp_neg_x = np.exp(-x)
        return (exp_x - exp_neg_x) / (exp_x + exp_neg_x)

    # softmax
    def softmax(x):
        return (np.exp(x) / np.exp(x).sum())

    def normalize_minmax(x):
        arr1 = (x - x.min()) / (x.max() - x.min())
        res = arr1 / arr1.sum()
        return res

    def normalize_mean_std(x):
        res = (x-x.mean())/x.std()
        return res

    def use_af(af_name, x):
        if (af_name=="relu"):
            return AFs.relu(x)
        if (af_name=="sig"):
            return AFs.sigmoid(x)
        if (af_name=="tanh"):
            return AFs.tanh(x)


class IMGProcessing:
    # Show the tab_images (images) side-by-side in a grid of frame_size
    @staticmethod
    def show_group_imgs(tab_images, nb_max=9, frame_size=(3, 3), gray=True):
        n_row, n_col = frame_size
        _, axs = plt.subplots(n_row, n_col, figsize=(12, 12))
        axs = axs.flatten()
        nb_shown = 0
        for img_path, ax in zip(tab_images, axs):
            image = skimage.io.imread(fname=img_path)
            if gray:
                ax.imshow(image, cmap='gray')
            else:
                ax.imshow(image)
            nb_shown += 1
            if nb_shown >= nb_max:
                break
        plt.show()

    # Copy all images in table tab_images to the folder dest_folder
    @staticmethod
    def copy_imgs_to(tab_imgs, dest_folder = "res/mnist_correct1s"):
        if not os.path.isdir(dest_folder):
            os.makedirs(dest_folder)

        print("Start copying images to folder: ", dest_folder)
        for img_file in tab_imgs:
            shutil.copy2(img_file,dest_folder)
            #print("#",end="")

        print("Copy finished")


    # Saves a table (2d list) to a file, 
    @staticmethod
    def save_tab(tab, file_path):
        with open(file_path, "a+") as f:
            # if (len(tab) <= 0):
            #     f.write("[]\n")
            #     return
            for line in tab:
                if (len(line) <= 0):
                    f.write("[];\n")
                    continue
                for i in range(len(line)-1):
                    f.write(str(line[i]) + ";")
                f.write(str(line[-1]))
                f.write("\n")

    @staticmethod
    def load_tab(file_path):
        tab = []
        with open(file_path, "r") as f:
            for line in f:
                t = line.strip().split(";")
                tab.append([int(x) for x in t])
        return tab



class DrawGraph:

    @staticmethod
    def draw_bars(data, label="Data"):

        x_axis = np.arange(1, len(data)+1)
        plt.bar(x_axis, data, label=label)
        plt.legend()
        plt.show()


    @staticmethod
    # Show the tab_images (images) side-by-side in a grid of frame_size
    def draw_multi_bars(data, activation_max, nb_frames = (2,2), frame_size = 16):
        n_row, n_col = nb_frames
        _, axs = plt.subplots(n_row, n_col, figsize=(frame_size, frame_size))
        axs = axs.flatten()
        nap = 0
        for nap_layer, ax in zip(data, axs):
            x_axis = np.arange(1, len(nap_layer) + 1)
            nap_layer /= activation_max
            ax.bar(x_axis, nap_layer, label=f'NAP layer {nap}')
            ax.legend(loc=1)
            nap += 1
        plt.show()
        
        
class FunctionsHelper:
    
    @staticmethod
    def count_images(folder_path, img_extension=".jpg"):
        """Count the number of images in a path

        Args:
            folder_path (str): Folder path 
            img_extension (str)
        """
        folder = Path(folder_path)
        return sum(1 for file in folder.rglob('*') if file.suffix.lower() == img_extension)
                
            
            
        