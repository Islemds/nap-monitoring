import glob
import os
import warnings
import time
import csv
import torch
from datetime import datetime
from scipy.spatial import distance
from nap import NAP
import results
from itertools import product
from napath import NAPath
import results as res
import NAP_testing_functions as tst
from helpers import AFs
import numpy as np
from utils import napathing, naping, monitoring
from nn_builder import ONNXReader


# Model and data paths
onnx_file = r"./data_cifar/NN_models/vgg16_customfc.onnx"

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


nn = NAP.get_NN_ONNX(onnx_file, actFun="relu")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device used: {device}")
nn = nn.to(device)
nn.eval()
print(f"actFun: {nn.dense_weights}")