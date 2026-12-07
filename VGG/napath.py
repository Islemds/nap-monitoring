import math
import glob
import skimage
from skimage import io
import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans
import helpers
from nap import NAP
from nn_builder import ONNXReader
from helpers import AFs
from itertools import product
import itertools
from tqdm import tqdm
import torch
import warnings

from read_data import image_processing

class NAPath:
    """This class is used to provide the similarity between NAPs."""
    
    def __init__(self, active_paths=None, inactive_paths=None, classe=None, data_size=0, data_path="", delta=None):
        self.active_paths = active_paths if active_paths is not None else []
        self.inactive_paths = inactive_paths if inactive_paths is not None else []
        self.classe = classe
        self.data_size = data_size
        self.data_path = data_path
        self.delta = delta
    
    def build_napath(self, nn, h_size, delta, data_path, sample_size=-1, classe=None, verbos=False):
        self.data_path = data_path
        self.delta = delta
        self.classe = classe
        
        # Get path activations for correctly classified images
        path_activations, jpgfiles, wrong_class_img = self.get_NAPath_correct_class(
            nn, h_size, data_path, cur_class=classe, nb_samples=sample_size
        )

        if verbos:
            print(f"path_activation, jpgfiles, wrong_class_img: {len(path_activations)}, {len(jpgfiles)}, {len(wrong_class_img)}")
            print("\nPath activations [nbr_act, nbr_inact]:")
            for path, counts in path_activations.items():
                print(f"Path {path}: {counts} (Sum: {sum(counts)})")
            print(f"Total images processed: {len(jpgfiles)}")
        
        # Sort the active and inactive paths based on their occurrence
        sorted_active_paths = dict(sorted(path_activations.items(), key=lambda item: item[1][0], reverse=True))

        # Calculate the number of images needed for a path's neurons to be considered active
        nb_actives = int(len(jpgfiles) * self.delta) if self.delta is not None else 1
        if verbos:
            print(f"nb_actives: {nb_actives}")

        # Identify neurons active in at least nb_actives images
        active_rows = {key: value for key, value in sorted_active_paths.items() if value[0] >= nb_actives}
        self.active_paths = list(active_rows.keys())
        if verbos:
            print(f"Number of active paths: {len(self.active_paths)}")
        
        # Filter images where all active paths are activated
        in_napath_images, out_napath_images = self.get_delta_active_images(jpgfiles, self.active_paths, nn)
        if verbos:
            print(f"nap_images: {len(in_napath_images)}, outnap_images: {len(out_napath_images)}")
        
        # Update path activations for correctly classified images
        self.get_NAPaths_tab_imgs(nn, h_size, in_napath_images, cur_class=classe, nb_samples=sample_size)
        
    def get_NAPaths_tab_imgs(self, nn, h_size, tab_imgs, cur_class=-1, verbos=False, nb_samples=-1):
        actFun = nn.af
        jpgfiles = []
        wrong_class_img = []
        seen_samples = 0
        ReferenceImage = self.all_paths(h_size)
        path_activations = {tuple(path): [0, 0] for path in ReferenceImage}

        # for file in tqdm(tab_imgs, desc="Processing images"):
        for file in tab_imgs:
            x = image_processing(file)
            with torch.no_grad():
                y = nn.feedforward(x, actFun)
            
            if cur_class == -1 or (cur_class == np.argmax(y)):
                jpgfiles.append(file)
                hidden_activations = []
                for i in range(len(nn.dense_weights) - 1 ):
                    h = np.copy(nn.hiddens[i])
                    # Flatten the activations if multi-dimensional (e.g., for CNN feature maps)
                    h = h.flatten()
                    # Ensure the flattened size matches h_size[i]
                    if h.shape[0] != h_size[i]:
                        raise ValueError(f"Activation size {h.shape[0]} does not match expected size {h_size[i]} for layer {i}")
                    h[h > 0] = 1
                    h[h <= 0] = 0
                    hidden_activations.append(h)
                
                # Count paths as active or inactive
                for path in ReferenceImage:
                    is_active = True
                    neuron_idx_0 = path[0]
                    neuron_idx_1 = path[1]
                    
                    if int(hidden_activations[0][neuron_idx_0]) == 1 and int(hidden_activations[1][neuron_idx_1]) == 1:
                        path_activations[tuple(path)][0] += 1
                    elif int(hidden_activations[0][neuron_idx_0]) == 0 and int(hidden_activations[1][neuron_idx_1]) == 0:
                        path_activations[tuple(path)][1] += 1
            else:
                wrong_class_img.append(file)
            seen_samples += 1
            if seen_samples >= nb_samples and nb_samples > 0:
                break
            
        if verbos:
            print("\nPath activations [nbr_act, nbr_inact] in get_NAPaths_tab_imgs:")
            for path, counts in path_activations.items():
                print(f"Path {path}: {counts} (Sum: {sum(counts)})")
            print(f"Total images processed: {len(jpgfiles)}")
        
        # Sort the active and inactive paths based on their occurrence
        sorted_active_paths = dict(sorted(path_activations.items(), key=lambda item: item[1][0], reverse=True))
        sorted_inactive_paths = dict(sorted(path_activations.items(), key=lambda item: item[1][1], reverse=True))
        
        # Identify neurons active in at least nb_actives images
        active_rows = {key: value for key, value in sorted_active_paths.items() if value[0] >= len(tab_imgs)}
        self.active_paths = list(active_rows.keys())
        
        # Identify inactive paths
        inactive_rows = {key: value for key, value in sorted_inactive_paths.items() if value[1] >= len(tab_imgs)}
        self.inactive_paths = list(inactive_rows.keys())
        
        if verbos:
            print(f"Number of active paths: {len(self.active_paths)}")
            print(f"Number of inactive paths: {len(self.inactive_paths)}")

        # Update NAP attributes
        self.classe = cur_class
        self.data_size = len(tab_imgs)
    
    @staticmethod
    def get_NAPath_correct_class(nn, h_size, dir_files, cur_class, nb_samples):
        actFun = nn.af
        jpgfiles = []
        wrong_class_img = []
        seen_samples = 0
        ReferenceImage = NAPath.all_paths(h_size)
        path_activations = {tuple(path): [0, 0] for path in ReferenceImage}

        path_hidden_activations = [np.zeros(h_size[i]) for i in range(len(nn.dense_weights) - 1 )]
        
        for file in tqdm(glob.glob(dir_files), desc="Processing images"):
            x = image_processing(file)
            with torch.no_grad():
                y = nn.feedforward(x, actFun)
            
            if cur_class == np.argmax(y):
                jpgfiles.append(file)
                hidden_activations = []
                for i in range(0, len(nn.dense_weights) - 1 ):
                    h = np.copy(nn.hiddens[i])
                    h = h.flatten()
                    if h.shape[0] != h_size[i]:
                        raise ValueError(f"Activation size {h.shape[0]} does not match expected size {h_size[i]} for layer {i}")
                    h[h > 0] = 1
                    h[h <= 0] = 0
                    hidden_activations.append(h)

                    path_hidden_activations[i] = path_hidden_activations[i] + h 

                # Count paths as active or inactive
                for path in ReferenceImage:
                    is_active = True
                    neuron_idx_0 = path[0]
                    neuron_idx_1 = path[1]
                    
                    if int(hidden_activations[0][neuron_idx_0]) == 1 and int(hidden_activations[1][neuron_idx_1]) == 1:
                        path_activations[tuple(path)][0] += 1
                    elif int(hidden_activations[0][neuron_idx_0]) == 0 and int(hidden_activations[1][neuron_idx_1]) == 0:
                        path_activations[tuple(path)][1] += 1
            
            else:
                wrong_class_img.append(file)
           
            
            seen_samples += 1
            if seen_samples >= nb_samples and nb_samples > 0:
                break
        
        return path_activations, jpgfiles, wrong_class_img
    
    @staticmethod
    def get_delta_active_images(set_init_images, active_paths, nn):
        in_napath_images = []
        out_napath_images = []
        
        for img in tqdm(set_init_images, desc="Processing images"):
            x = image_processing(img)
            with torch.no_grad():
                y = nn.feedforward(x, nn.af)
            
            in_napath = True
            for path in active_paths:
                path = list(path)
                path_activated = True
                for i, neuron_idx in enumerate(path):
                    h = nn.hiddens[i].flatten()
                    if h[neuron_idx] <= 0:
                        path_activated = False
                        break
                if not path_activated:
                    in_napath = False
                    break
            if in_napath:
                in_napath_images.append(img)
            else:
                out_napath_images.append(img)
        
        return in_napath_images, out_napath_images   
    
    @staticmethod
    def all_paths(h_size):
        active_nodes = [list(range(size)) for size in h_size]
        return [list(p) for p in itertools.product(*active_nodes)]
    
    @staticmethod
    def get_NN_ONNX(onnx_file, actFun="relu"):
        """
        Charge un modèle ONNX et le convertit en PyTorch.
        
        Args:
            onnx_file (str): Chemin vers le fichier ONNX
            actFun (str): Fonction d'activation ("relu", "tanh", "sigmoid", "none")
        
        Returns:
            nn (NNBuilder): Modèle neural network
        """
        reader = ONNXReader()
        layers_info = reader.onnx2nnet(onnx_file)
        if layers_info is None or len(layers_info) == 0:
            raise ValueError("Échec de l'extraction des paramètres du modèle")
        neural_network = reader.onnxToNN(actFun)
        return neural_network
    
    def save_napath(self, dir_root=""):
        save_tab_file = dir_root + "NAPath_c" + str(self.classe) + "_" + str(self.delta)
        
        with open(save_tab_file, "w") as f:
            f.write(f'NAPath of class: {self.classe}\n')
            f.write(f'Delta = {self.delta}\n')
            f.write(f'Inputs path: {self.data_path}\n')
            f.write("\n")
            f.write("Active paths indices:\n")
            f.write(str(self.active_paths))
            f.write("\n")
        
        with open(save_tab_file, "a+") as f:
            f.write("\n")
            f.write("Inactive paths indices:\n")
            f.write(str(self.inactive_paths))
            f.write("\n")
            f.write(f'Covered inputs: {self.data_size} \n\n')
            f.write(f'NAPath of class {self.classe}, has {len(self.active_paths)} active paths\n')
            f.write(f'NAPath of class {self.classe}, has {len(self.inactive_paths)} inactive paths\n')
    
    def loadNAPath(self, file_path):
        try:
            with open(file_path, "r") as f:
                lines = f.readlines()
                classe = int(lines[0].strip().split(":")[-1])
                delta = float(lines[1].strip().split("=")[-1])
                data_path = lines[2].strip().split(":")[-1]

                active_paths_start = None
                for i, line in enumerate(lines):
                    if line.strip().startswith("Active paths indices:"):
                        active_paths_start = i + 1
                        break

                inactive_paths_start = None
                for i, line in enumerate(lines):
                    if line.strip().startswith("Inactive paths indices:"):
                        inactive_paths_start = i + 1
                        break

                tab_active_paths = eval(lines[active_paths_start].strip())
                tab_inactive_paths = eval(lines[inactive_paths_start].strip())

                for line in lines:
                    line = line.strip()
                    if line.startswith("Covered inputs:"):
                        data_size = int(line.split(":")[-1].strip())
                        break

                self.__init__(active_paths=tab_active_paths, inactive_paths=tab_inactive_paths, classe=classe, delta=delta, data_size=data_size,
                            data_path=data_path)
        except FileNotFoundError:
            print(f"File not found: {file_path}")
        except Exception as e:
            print(f"An error occurred: {e}")
