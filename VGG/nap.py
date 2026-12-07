import glob
import skimage
from skimage import io

from tqdm import tqdm
from PIL import Image
from torchvision import transforms as T
import torch 
import torch.nn.functional as F

import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans

import warnings

import helpers
# from napath import NAPath
from nn_builder import ONNXReader
from helpers import AFs

from read_data import image_processing

class NAP:
    ''' Analyse NN by identifying active/inactive neurons for a class based on the inputs '''
    
    def __init__(self, active_nodes=[], inactive_nodes=[], classe=None, data_size=0, data_path="", delta=None):
        
        """
        - active_nodes (list): List of indices of active neurons per layer.
        - inactive_nodes (list): List of indices of inactive neurons per layer.
        - classe (int): Target class for NAP analysis.
        - data_size (int): Nbr of images in the dataset that we'll use it for the NAP construction.
        - data_path (str): Path to the dataset directory.
        - delta (float).
        """
        
        self.active_nodes = active_nodes
        self.inactive_nodes = inactive_nodes
        self.classe = classe
        self.data_size = data_size
        self.data_path = data_path
        self.delta = delta
        self.image_hidden_activations = None
        self.hidden_activations = None

    
    def build_nap(self, nn, h_size, delta=None, data_path="", sample_size=-1, classe=None):
        """
        Constructs a Neural Activation Pattern by identifying active/inactive neurons for a class's images.

        This method processes a set of images to determine which neurons are  active for correctly classified images of a given class. 
        It filters images based on delta and identifies neurons that are active in a specified percentage of correctly classified images.

        Parameters:
        - nn (object): NN model.
        - h_size (list): List of neuron nbr per hidden layer (example [224, 84]).
        - delta (float): 
        - data_path (str): 
        - sample_size (int): nbr of samples to process.
        - classe (int):.

        Variables:
        # - hidden_activations: List of arrays of neuron activations per layer. 
        - jpgfiles: List of paths for correctly classified images.
        - wrong_class_img: List of paths for misclassified images.
        - nb_actives: based on delta we define the number of images required to consider a neuron active.
        - temp_active_nodes: list of active neuron indices per layer.
        - nap_images: List of image paths where all active neurons are activated.
        - outnap_images: List of image paths where not all active neurons are activated.
        """
        self.data_path = data_path
        self.delta = delta
        
        # Get activations for correctly classified images
        hidden_activations, jpgfiles, wrong_class_img = self.get_NAPs_correct_class(
            nn, h_size, dir_files=data_path, nb_samples=sample_size, cur_class=classe
        )
    
        # Calculate number of images needed for a neuron to be considered active
        nb_actives = int(len(jpgfiles) * self.delta)  
        
        # Identify neurons active in at least nb_actives images
        temp_active_nodes = self.get_activeIdx(hidden_activations, nb_actives=nb_actives)
       
        # Filter images where all active neurons are activated
        nap_images, outnap_images = self.get_delta_active_images(jpgfiles, temp_active_nodes, nn)

        # Get hidden layer activations for each image
        # self.image_hidden_activations, self.hidden_activations = self.get_NAPs_tab_imgs(nn, h_size, nap_images, cur_class=classe, nb_samples=-1)
        
        # Update NAP attributes with final active/inactive neurons, classe and data_size
        self.get_NAPs_tab_imgs(nn, h_size, nap_images, cur_class=classe, nb_samples=-1)

        
    
    def get_NAPs_tab_imgs(self, nn, h_size, tab_imgs, cur_class, verbos=False, nb_samples=-1):
        """
        In this method we'll processes a list of images (tab_imgs) and updates the NAP object's active_nodes, inactive_nodes, classe, and data_size attributes.

        Parameters:
        - nn (object): Neural network model object.
        - h_size (list): List of neuron nbr per hidden layer.
        - tab_imgs (list): List of image file paths (nap_images).
        - verbos (bool): 
        - nb_samples (int): 
        - cur_class (int): 

        Variables:
        - actFun: Activation function used by the neural network.
        - hidden_activations: List of arrays to accumulate binary activations per layer.
        - jpgfiles: List of correctly classified image paths.
        - wrong_class_img: List of misclassified image paths.
        - seen_samples: Counter for processed images.
        """
        actFun = nn.af  # get the activation function
        
        # Initialize activation arrays with 0 for each hidden layer
        hidden_activations = []

        for i in range(len(nn.dense_weights) - 1):
            h = np.zeros(h_size[i])
            hidden_activations.append(h)

        jpgfiles = []  # Store paths of well classified images
        wrong_class_img = []  # Store paths of misclassified images
        seen_samples = 0  # Track number of processed images

        # Initialize list to store hidden layer activations for each image
        image_hidden_activations = []
        for file in tab_imgs:
            x = image_processing(file)
            with torch.no_grad():
                y = nn.feedforward(x, actFun)

            image_h = []  # Initialize list to store hidden layer activations for current image

            if (cur_class == -1) or (cur_class == np.argmax(y)):
                jpgfiles.append(file)
                # Process each hidden layer
                for i in range(0, len(nn.dense_weights) - 1):
                    h = np.copy(nn.hiddens[i])  # Copy hidden layer activations
                    # Binarization,  active neurons = 1 and Inactive neurons = 0
                    h[h > 0] = 1  
                    h[h <= 0] = 0  

                    if verbos:
                        print(f"h: {h}")
                    # Accumulate binary activations for all images
                    hidden_activations[i] = hidden_activations[i] + h

                    # Store hidden layer activations for current image
                    image_h.append(h)

                    if verbos:
                        print(f"\nhidden activations[{i}]: {hidden_activations[i]}")
                        print("--" * 20)
            else:
                wrong_class_img.append(file)  # Image is misclassified

            # Store hidden layer activations for current image
            image_hidden_activations.append((file, image_h))
            
            seen_samples += 1
            # break if sample limit is reached (nb_sample)
            if seen_samples >= nb_samples and nb_samples > 0:
                break
        # active in all images
        active_nodes = self.get_activeIdx(hidden_activations, nb_actives=len(tab_imgs))
        # inactive neurons (not active for all the images)
        inactive_nodes = self.get_activeIdx(hidden_activations, nb_actives=0)

        # Update NAP attributes
        self.active_nodes = active_nodes
        self.inactive_nodes = inactive_nodes
        self.classe = cur_class
        self.data_size = len(tab_imgs)
        
        return image_hidden_activations, hidden_activations
    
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
    
    @staticmethod
    def get_NAPs_correct_class(nn, h_size, dir_files="", nb_samples=-1, cur_class=-1, delta=0, verbos=False):
        
        """
        Calculates cumulative binary activations for correctly classified images.

        Summary:
        processes images (dir_files), identifies those well classified as the current class, and accumulates binary activations for neurons in each hidden layer.

        Parameters:
        - nn (object): nn model.
        - h_size (list): 
        - dir_files (str): image files.
        - nb_samples (int): 
        - cur_class (int):
        - delta (float): 
        - verbos (bool):

        Returns:
        - hidden_activations (list): Cumulative binary activations per layer.
        - jpgfiles (list):
        - wrong_class_img (list): 

        Variables:
        - hidden_activations: List of arrays for binary activations.
        """
        
        actFun = nn.af
        print(f"actFun: {actFun}")
        # print(f"\nDense weights shapes: {[w.shape for w in nn.dense_weights]}")
        # print(h_size)
        hidden_activations = [np.zeros(h_size[i]) for i in range(len(nn.dense_weights) - 1)]
        
        jpgfiles=[]; wrong_class_img=[];seen_samples=0
        for file in tqdm(glob.glob(dir_files), desc="Processing images"):
            x = image_processing(file)
            with torch.no_grad():
                y = nn.feedforward(x, activation_function=actFun)
            if cur_class == np.argmax(y):
                jpgfiles.append(file)
                
                # Accumulate binary activations
                for i in range(0, len(nn.dense_weights) - 1):
                    h = np.copy(nn.hiddens[i]) 
                    h[h > 0] = 1
                    h[h <= 0] = 0
                    
                    if verbos:
                        print(f"h: {h}")
                    hidden_activations[i] = hidden_activations[i] + h 
                    
                    if verbos:
                        print(f"\nhidden activations[{i}]: {hidden_activations[i]}")
                        print("--"*20)

            else:
                wrong_class_img.append(file)
                
            seen_samples += 1
            if seen_samples >= nb_samples and nb_samples > 0:
                break
        
        return hidden_activations, jpgfiles, wrong_class_img
    
    @staticmethod
    def get_activeIdx(activations, nb_actives):
        """
        Identifies neuron indices active at least nb_actives times.

        Summary:
        processes activation counts to find neurons that are active in at least
        a specified number of images (or inactive if nb_actives=0).

        Parameters:
        - activations (list): List of activation count arrays per layer.
        - nb_actives (int): Minimum number of activations to consider a neuron active.

        Returns:
        - active_indices (list): List of active (inactive) neuron indices per layer.
        """
        
        active_indices =[]
        for actives in activations:
            actives = actives[0]
            if nb_actives > 0 :
                indices = np.where(actives >= nb_actives) # Active neurons
            else:
                indices = np.where(actives == nb_actives) # # Inactive neurons (nb_actives = 0)
            active_indices.append(indices[0])
        return active_indices
    
    @staticmethod 
    def calc_nb_nodes(active_indices, last_layer=False, verbos=False):
        """
        Counts all active or inactive neurons across the nn's layers (sums the number of active or inactive neurons across all layers).

        Parameters:
        - active_indices (list): List of neuron indices per layer.

        Returns:
        - nb_nodes (int): Total number of neurons.

        Variables:
        - nb_actives: Number of neurons in a layer.
        """
        if  last_layer:
            nb_nodes = 0
            nb_actives = np.asarray(active_indices).shape[0]
            nb_nodes += nb_actives
            if verbos:
                    print(f"active nodes on layer {i+1} is : {nb_actives}")
                    print(active_indices[i], "\n")
            return nb_nodes
        else:
            nb_nodes = 0
            for i in range(len(active_indices)):
                nb_actives = np.asarray(active_indices[i]).shape[-1]
                nb_nodes += nb_actives
                if verbos:
                    print(f"active nodes on layer {i+1} is : {nb_actives}")
                    print(active_indices[i], "\n")
            return nb_nodes
    
    @staticmethod 
    def calc_nb_paths(active_indices, verbos=False):
        
        """
        Calculates the total number of activation paths.

        Summary:
        we get the nbr of active paths by computing the product of the number of active neurons per layer.

        Parameters:
        - active_indices (list): List of neuron indices per layer.
        - verbos (bool): If True, print per-layer details.

        Returns:
        - nb_paths (int): Total number of paths.

        Variables:
        - nb_actives: Number of neurons in a layer.
        """
        
        nb_paths = 1
        for i in range(len(active_indices)):
            nb_actives = np.asarray(active_indices[i]).shape[-1]
            nb_paths *= nb_actives
            if verbos:
                print(f"active nodes on layer {(i+1)} is : {nb_actives}")
                print(active_indices[i], "\n")
        return nb_paths
            
    @staticmethod 
    def get_delta_active_images(set_init_images, active_nodes, nn):
        
        """
        Filters images where all specified active neurons are activated.

        Summary:
        This method checks each image to ensure all active neurons are activated, and then
        separating images into those that fully activate the NAP and those that do not.

        Parameters:
        - set_init_images (list): List of image file paths (correctly classified images).
        - active_nodes (list): List of active neuron indices per layer.
        - nn (object): Neural network model.

        Returns:
        - in_nap_images (list): Images where all active neurons are activated.
        - out_nap_images (list): Images where not all active neurons are activated.
        """

        in_nap_images = []
        out_nap_images = []

        # for img in set_init_images:
        for img in tqdm(set_init_images, desc="Processing images"):
            x = image_processing(img)
            with torch.no_grad():
                y = nn.feedforward(x)
            in_nap = True
            no_nap_added = False
            i = 0
            while i < (len(active_nodes)) and in_nap:
                h = nn.hiddens[i][0]
                for j in active_nodes[i]:
                    if h[j] <= 0: # Inactive neuron
                        in_nap = False
                        out_nap_images.append(img)
                        no_nap_added = True
                        break
                i += 1
            if in_nap:
                in_nap_images.append(img)
            elif not no_nap_added:
                out_nap_images.append(img)

        return in_nap_images, out_nap_images  
         

    def save_nap(self, dir_root=""):
        
        """
        Saves NAP details.

        Parameters:
        - dir_root (str): folder to save the NAP file.

        Variables:
        - save_tab_file: Path to the output file.
        - nb_nodes: Total number of active/inactive neurons.
        - nb_paths_active: Number of active paths.
        - nb_paths_inactive: Number of inactive paths.
        """
        
        
        save_tab_file = dir_root + "NAP_c" + str(self.classe)+ "_" + str(self.delta)

        with open(save_tab_file, "w") as f:
            f.write(f'NAP of class: {self.classe}\n')
            f.write(f'Delta = {self.delta}\n')
            f.write(f'Inputs path: {self.data_path}\n')
            f.write("\n")
            nb_nodes = NAP.calc_nb_nodes(self.active_nodes, verbos=False)
            f.write("Active nodes indices:\n")
        helpers.IMGProcessing.save_tab(self.active_nodes, save_tab_file)

        with open(save_tab_file, "a+") as f:
            f.write("\n")
            nb_nodes = NAP.calc_nb_nodes(self.inactive_nodes, verbos=False)
            f.write("Inactive nodes indices:\n")
        helpers.IMGProcessing.save_tab(self.inactive_nodes, save_tab_file)

        with open(save_tab_file, "a+") as f:
            f.write("\n")
            f.write(f'Covered inputs: {self.data_size} \n\n')
            # napath = NAPath(self)
            nb_paths_active = NAP.calc_nb_paths(self.active_nodes)
            f.write(f'NAPath of class {self.classe}, has {nb_paths_active} active paths\n')
            nb_paths_inactive = NAP.calc_nb_paths(self.inactive_nodes)
            f.write(f'NAPath of class {self.classe}, has {nb_paths_inactive} inactive paths\n')
                       

    
    def loadNAP(self, file_path, nb_layers=2):
        
        """
        Loads NAP details from a file.
        
        Parameters:
        - file_path (str): Path to the NAP file.
        - nb_layers (int): Number of hidden layers.

        Variables:
        - tab_act: List of active neuron indices per layer.
        - tab_inact: List of inactive neuron indices per layer.
        - classe: Class identifier.
        - data_size: Number of images correctly classified images, and activate all the neurons that distinguish the class.
        - data_path: Dataset path.
        - nb_active_path: Number of active paths.
        - nb_inactive_path: Number of inactive paths.
        """
        
        tab_act = []
        tab_inact = []
        with open(file_path, "r") as f:
            # first 5 rows containing details about the NAP:
            # classe, data_size and data path
            # Followed by 2 rows (tex!!ùt, no need to save them)
            lines = f.readlines()

            classe = int(lines[0].strip().split(":")[-1])
            delta = float(lines[1].strip().split("=")[-1])
            data_path = lines[2].strip().split(":")[-1]

            # The next nb_layers rows are active nodes, row/layer
            start1 = 5
            end = start1 + nb_layers
            for row in lines[start1:end]:
                t = row.strip().split(";")
                if t[0] =='[]':
                    tab_act.append([])
                else:
                    tab_act.append([int(x) for x in t])
                    
            # the last lines (nb_layers) are inactive nodes, row/layer
            start2 = end+2
            end = start2 + nb_layers
            for row in lines[start2:end]:
                t = row.strip().split(";")
                if t[0] =='[]':
                    tab_inact.append([])
                else:
                    tab_inact.append([int(x) for x in t])
                
            line_index = end + 1
            data_size = int(lines[line_index].strip().split(":")[-1])
            
            line_index = line_index + 2
            nb_active_path = int(lines[line_index].strip().split(" ")[-3])
            
            line_index = line_index + 1
            nb_inactive_path = int(lines[line_index].strip().split(" ")[-3])

        self.__init__(active_nodes=tab_act, inactive_nodes=tab_inact, classe=classe, delta=delta, data_size=data_size,
                      data_path=data_path)
    
                
    def is_image_in_nap(self, img, nn):
        
        """
        evaluates an image to determine if it matches the NAP by checking if all active neurons are activated and all inactive neurons are not.

        Parameters:
        - img (str): Path to the image file.
        - nn (object): NN model.

        Returns:
        - in_nap (bool): True if the image matches the NAP.
        - x_class (int): Predicted class of the image.

        Variables:
        - y: Model output.
        - active_nodes: List of active neuron indices.
        - inactives_nodes: List of inactive neuron indices.
        - in_nap: indicate NAP match.
        """
        
        x = image_processing(img)
        with torch.no_grad():
            y = nn.feedforward(x)
        
        x_class = np.argmax(y)
        active_nodes = self.active_nodes
        inactives_nodes = self.inactive_nodes
        in_nap = True
        i=0
        k=0
        while i < (len(active_nodes)) and in_nap:
            h = nn.hiddens[i]
            for j in active_nodes[i]:
                if h[j] <= 0: # Active neuron is not activated
                    in_nap = False
                    break
                for k in inactives_nodes[i]:
                    if h[k] > 0 : # Inactive neuron is activated
                        in_nap = False
                        break
            i += 1
            
        return in_nap, x_class

