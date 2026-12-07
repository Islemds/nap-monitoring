import glob
import numpy as np
import warnings
import torch

from nap import NAP
from napath import NAPath
from monitoring import Monitor
from nn_builder import ONNXReader
from helpers import FunctionsHelper, AFs
from tqdm import tqdm


from results import loadNaps, loadNAPaths

from read_data import image_processing


def test_loadNAP(file_path, h_size, verbos=False):
    """load the saved nap

    Args:
        file_path (str): path of the saved nap
        h_size (list): the size of the hidden layer
        verbos (bool, optional):Defaults to False.

    Returns:
        nap: returns the loaded nap
    """
    # Create a NAP object
    nap = NAP()
    nb_layers = np.shape(h_size)[0]
    
    # laod the nap 
    nap.loadNAP(file_path=file_path, nb_layers=nb_layers)
    
    if verbos:
        print(f"NAP of class: {nap.classe}")
        print(f"Active nodes: ")
        for i in range(len(nap.active_nodes)):
            print(f"Number of active nodes in layer {str(i+1)} is: {np.shape(nap.active_nodes[i])}")
        print("\nInactive nodes")
    
        for i in range(len(nap.inactive_nodes)):
            print(f"Number of inactive nodes in layer {str(i+1)} is: {np.shape(nap.inactive_nodes[i])}")
    
    return nap

def test_loadNAPaths(file_path, verbos=False):
    """Load the saved napath

    Args:
        file_path (str): path of the saved napath
        verbos (bool, optional): Defaults to False.
        
    Returns:
        napath: return the loaded napath
    """
    # Create a NAPath object
    napath = NAPath()
    
    # load the napath
    napath.loadNAPath(file_path=file_path)
    
    if verbos:
        print(f"NAPath of class: {napath.classe}")
        print(f"Active paths: ")
        for i in range(len(napath.active_paths)):
            print(f"Number of active nodes in layer {str(i+1)} is: {np.shape(napath.active_paths[i])}")
        print("\nInactive paths")
    
        for i in range(len(napath.inactive_paths)):
            print(f"Number of inactive paths in layer {str(i+1)} is: {np.shape(napath.inactive_paths[i])}")
    
    return napath

def test_nap_in_out_class(onnx_file, nap_path, h_size, imgs_path):
    """Examine if the images are within a specific NAP

    Args:
        nap_path (str): the saved NAP file
        h_size (list): the size of the hidden layers
        imgs_path (str): the directory of the images to test
    """
    # compute the number of imgs in a directory
    nbr_imgs = FunctionsHelper.count_images(imgs_path.strip().split("/*")[0])
    nb_layers = int(np.shape(h_size)[0])
    # load the nao
    nap = test_loadNAP(file_path=nap_path, h_size=h_size)
    # get the nn model
    nn = NAP.get_NN_ONNX(onnx_file)
    
    nb_inNAP = 0 # to coount the nmbr of imgs within the NAP
    # iterate over all the images in the directory
    for img in glob.glob(imgs_path):
        # xheck if the img is within the nap
        isNap, imgclass = nap.is_image_in_nap(img=img, nn_model=nn)
        if isNap:
            print(f"The Image: {img} is in NAP: {nap} and its class is: {imgclass}")
            nb_inNAP += 1
            
    
    print(f"\n\nIn: {imgs_path} there are {nb_inNAP} images within this NAP from {nbr_imgs} Image.")
    
    
def test_monitoring(nn, naps_dir, h_size, cur_class, test_image=r"", rate_actives=0.7):
    """checks if the input image's predicted class matches the class of the closest NAP

    Args:
        naps_dir (str): directory that contain the precomputed NAPs
        h_size (list): 
        test_image (str, optional): path of the input img to test. Defaults to r"".

    Returns:
        tuple that contain a variable that indicates if there is an alarm raised, the class of the cloeset NAP, and the predicted class of the input img using the nn model
    """
    # get the number of the layers
    nb_layers = np.shape(h_size)[0]
    # load the saved NAP
    tab_naps = loadNaps(naps_path=naps_dir, h_size=h_size)
    
    input = test_image
    
    # create a monitor object
    monitor = Monitor(nap_list=tab_naps, input=input, nn_model=nn)
    # check if there is an alarm raised
    alarme, nap_class, model_class, similarity, nap_x, noises = monitor.send_NAP_alarm(h_size, cur_class=cur_class, rate_actives=rate_actives)
    if not alarme:
        print(f"Both model and NAP predict class: {nap_class}")
    else:
        print(f"Alarm raised! Model predicts: {model_class}, NAP predicts: {nap_class}")
    
    return (alarme, nap_class, model_class)
    
def test_set_imgs_alarms(nn, naps_dir, h_size, dir_files, cur_class, rate_actives=0.8):
    """Monitor a set og images by checking if the input images classes (model prediction) matche the classes of the closest NAPs.

    Args:
        naps_dir (str): directory that contain the precomputed NAPs
        h_size (list): 
        dir_files (str): directory of the inpus images
        cur_class (int): true class of the input images
        rate_actives (float, optional): Defaults to 0.8.
    """
    actFun = nn.af
    nb_layers = np.shape(h_size)[0]
    # load the precomputed NAPs 
    tab_naps = loadNaps(naps_path=naps_dir, h_size=h_size)

        
    nb_misclassified, nb_imgs, correct_alarms, all_alarms = 0, 0, 0, 0
    
    # iterate over all input images
    for file in tqdm(glob.glob(dir_files), desc="Processing images"):
        nb_imgs += 1
        # get the model prediction for each img
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        
        # check if the model prediction class matches the true class
        if (cur_class != np.argmax(y)):
            print(f"\nNN model classifies '{file}' as {np.argmax(y)}, true class: {cur_class}")
            nb_misclassified += 1
            
            # create a monitor object
            monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)
            # check if there is an alarm
            alarme, nap_class, model_class, similarity, nap_x, noises = monitor.send_NAP_alarm(h_size, cur_class, rate_actives=rate_actives)
            
            if alarme:
                print("Alarme Raised!!!")
                all_alarms += 1
                
                if nap_class == cur_class:
                    correct_alarms += 1
        
    print(f"\n\nMisclassified images: {nb_misclassified} from {nb_imgs} Image")
    print(f"Alarms raised: {all_alarms}, correct alarms: {correct_alarms}")
    
    return  nb_misclassified, nb_imgs, correct_alarms, all_alarms       


def AlarmOneClass(onnx_file,naps_dir, h_size, dir_files, cur_class, rate_actives=0.8):
    """Monitor a set og images by checking if the input images classes (model prediction) matche the classes of the closest NAPs.

    Args:
        naps_dir (str): directory that contain the precomputed NAPs
        h_size (list): 
        dir_files (str): directory of the inpus images
        cur_class (int): true class of the input images
        rate_actives (float, optional): Defaults to 0.8.
    """
    # create a nn model
    nn = NAP.get_NN_ONNX(onnx_file)
    actFun = nn.af
    nb_layers = np.shape(h_size)[0]
    # load the precomputed NAPs 
    tab_naps = loadNaps(naps_path=naps_dir, h_size=h_size)

    nb_imgs, all_alarms, correct_alarms, false_alarms, nb_misclass = 0, 0, 0, 0, 0
    correct_reclassified = 0 # Number of correct rectification of misclassification.
    
    # iterate over all input images
    for file in glob.glob(dir_files): 
        nb_imgs += 1
        # get the model prediction for each img
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        
        # check if the model prediction class matches the true class
        if (cur_class != np.argmax(y)):
            print(f"\nNN model classifies '{file}' as {np.argmax(y)}, true class: {cur_class}")
            nb_misclassified += 1
            
            # create a monitor object
            monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)
            # check if there is an alarm
            alarme, nap_class, model_class, similarity, nap_x, noises  = monitor.send_NAP_alarm(h_size, rate_actives=rate_actives)
            
            if alarme:
                print("Alarme Raised!!!")
                all_alarms += 1
                correct_alarms += 1
                
                if nap_class == cur_class:
                    correct_alarms += 1
    print(f"\n\nMisclassified images: {nb_misclassified} from {nb_imgs} Image")
    print(f"Alarms raised: {all_alarms}, correct alarms: {correct_alarms}")
    
    return  nb_misclassified, nb_imgs, correct_alarms, all_alarms     
    
############### NAPath ############
def get_nb_commun_paths(nap1, nap2, verbos=False):
    """Compute the number of common active and inactive paths between nap1 and nap2

    Args:
        nap1 (Nap):
        nap2 (Nap):
        verbos (bool, optional): Defaults to False.

    Returns:
        tuple: a tuple that contain the number of common active and inactive paths
    """
    commun_actives, commun_inactives = Monitor.compare_twoNaps(nap1, nap2)
    if verbos:
        print("\nNumber of active nodes of the NAP1: ", NAP.calc_nb_nodes(nap1.active_nodes))
        print("Number of active nodes of the NAP2: ", NAPath.calc_nb_nodes(nap2.active_nodes))
        print("Number of commun active nodes = ",  commun_actives)
        
    # compare nap1 and nap2 and get the nmbr of active common active and inactive nodes
    active_nodes, inactive_nodes = NAPath.compare_twoNapaths(nap1, nap2)
    # get the number of active and inactive paths
    nb_active_paths = NAPath.calc_nb_paths(active_nodes)
    nb_inactive_paths = NAPath.calc_nb_paths(inactive_nodes)
    if verbos:
        print(f"\nNumber of active paths of the NAP1: {NAPath.calc_nb_paths(nap1.active_nodes)}")
        print(f"\nNumber of active paths of the NAP2: {NAPath.calc_nb_paths(nap2.active_nodes)}")
        print(f"Size of commun active paths is: {nb_active_paths}")
    
    return nb_active_paths, nb_inactive_paths
    
def test_napath_monitoring(nn, napaths_dir, h_size, cur_class, test_image, rate_actives=0.9, verbos = False):
    """Monitor an image by checking if the input image class (model prediction) match the clas of the closest NAPath.

    Args:
        naps_dir (str): directory that contain the precomputed NAPs
        h_size (list): the size of hidden layers
        test_image (str): the path of the input image to tesrt
        rate_actives (float, optional): Defaults to 0.9.
        verbos (bool, optional): Defaults to False.

    Returns:
        tuple: tuple that contain a boolean variable that indicates if there is an alarm raised, the class of the cloeset NAPath, and the predicted 
        class of the input img using the nn model
    """
    nb_layers = np.shape(h_size)[0]
    # load the precomputed NAPaths
    tab_napaths = loadNAPaths(napath_files = napaths_dir)
    print("-------------------------")
    print(f"tab_napaths")
    print("-------------------------")
    
    input = test_image
    # create a monitor object
    monitor = Monitor(nap_list=tab_napaths, input=input, nn_model=nn)
    # check if there is an alarm have been raised
    alarme, napath_class, model_class, similarity, napath_x, noises = monitor.send_alarm_napath(h_size=h_size, cur_class=cur_class, rate_actives=rate_actives, verbos=verbos)
    if not alarme:
        print(f"Both model and NAPath predict class: {napath_class}")
    else:
        print(f"Alarm raised! Model predicts: {model_class}, NAPath predicts: {napath_class}")
    
    return (alarme, napath_class, model_class)
    
def test_napath_alarm_imgs(nn, napaths_dir, h_size, test_images, cur_class,rate_actives=0.8):
    """Monitor a set of images by checking if the input images classes (model prediction) matche the classes of the closest NAPath.

    Args:
        nnaps_dir (str): directory that contain the precomputed NAPs
        h_size (list): the size of hidden layers
        test_images (str): directory of the input images to test
        cur_class (int): the truee clss of the input images
        rate_actives (float, optional): _description_. Defaults to 0.8.
    """
    actFun = nn.af
    nb_layers = np.shape(h_size)[0]

    # load the precomputed NAPaths
    tab_napaths = loadNAPaths(napath_files = napaths_dir)

    nb_misclassified, nb_imgs, correct_alarms, all_alarms= 0, 0, 0, 0
    
    # iterate over all the images
    for file in tqdm(glob.glob(test_images), desc="Processing images"):
        nb_imgs += 1
        # obtain the model cmass prediction
        x = image_processing(file)   
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        # check if the predicted class matches to the true class
        if (cur_class != np.argmax(y)):
            print(f"\nNN model classifies '{file}' as {np.argmax(y)}, true class: {cur_class}")
            nb_misclassified += 1
            
            # create a monitor object 
            monitor = Monitor(napath_list=tab_napaths, input=file, nn_model=nn)
            # examine if there is an alarm  
            alarme, nap_class, model_class, similarity, napath_x, noises  = monitor.send_alarm_napath(h_size=h_size, cur_class=cur_class, rate_actives=rate_actives)
            
            if alarme:
                print("Alarme Raised!!!")
                all_alarms += 1
                
                if nap_class == cur_class:
                    correct_alarms += 1
        
    print(f"\n\nMisclassified images: {nb_misclassified}")
    print(f"Alarms raised: {all_alarms}, correct alarms: {correct_alarms}")
            
    return nb_misclassified, nb_imgs, correct_alarms, all_alarms
        
def compare_two_nap_files(nap_file1, nap_file2, h_size, verbos=False):
    nap1 = test_loadNAP(file_path=nap_file1, h_size=h_size)
    nap2 = test_loadNAP(file_path=nap_file2, h_size=h_size)
    
    warnings_issued = False
    
    for i in range(len(nap1.active_nodes)):
        n1 = nap1.active_nodes[i]
        n2 = nap2.active_nodes[i]
        print(f"n1: {n1}")
        print(f"n2: {n2}")
        
        if n1 == n2:
            if verbos:
                print(f"The Naps are identique for the layer :{i+1}")
        else:
            warnings.warn(f"The NAPs are not identique for the layer: {i+1}...")
            warnings_issued = True
            break
            
    for i in range(len(nap1.inactive_nodes)):
        n1 = nap1.inactive_nodes[i]
        n2 = nap2.inactive_nodes[i]
        
        if n1 == n2:
            if verbos:
                print(f"The Naps are identique for the layer :{i+1}")
        else:
            warnings.warn(f"The NAPs are not identique for the layer: {i+1}...")
            warnings_issued = True
            break
    
    # Compare the NAPaths after getting that we have the same neurons in  the patterns:
    nb_active_paths_1 = NAP.calc_nb_paths(nap1.active_nodes)
    nb_active_paths_2 = NAP.calc_nb_paths(nap2.active_nodes)
    if nb_active_paths_1!= nb_active_paths_2:
        warnings.warn("The number of Active paths is not identiques for the two NAP file...")
        warnings_issued = True
    
    nb_inactive_paths_1 = NAP.calc_nb_paths(nap1.inactive_nodes)
    nb_inactive_paths_2 = NAP.calc_nb_paths(nap2.inactive_nodes)
    if nb_inactive_paths_1!= nb_inactive_paths_2:
        warnings.warn("The number of Inactive paths is not identiques for the two NAP file...")
        warnings_issued = True
    
    if nap1.classe!= nap2.classe:
        warnings.warn(f"The classes in the NAPs file are not similar...")
        warnings_issued = True
    
    if nap1.data_size!= nap2.data_size:
        warnings.warn(f"The Data Size in the NAPs file are not similar...")
        warnings_issued = True
    
    if nap1.delta!= nap2.delta:
        warnings.warn(f"The Delta values are not the same, the comparison should be done for the same delta value.... ")
        warnings_issued = True
    print(f"nb_active_paths_1={nb_active_paths_1} | nb_active_paths_2={nb_active_paths_2}")
    print(f"nb_inactive_paths_1={nb_inactive_paths_1} | nb_active_paths_2={nb_active_paths_2}")
    print(f"classe={nap1.classe} | classe={nap2.classe}")
    print(f"data_size={nap1.data_size} | data_size={nap2.data_size}")
    print(f"delta1={nap1.delta} | delta2={nap2.delta}")

    
    if not warnings_issued:
        print("\033[32mThe files are Similar\033[0m")
    else:
        print("\033[31mThe files are not similar\033[0m")

