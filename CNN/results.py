import glob
import warnings
import numpy as np
import os
from nap import NAP
from monitoring import Monitor
from helpers import AFs
import csv
import re
from tqdm import tqdm
import torch
from napath import NAPath

from read_data import image_processing


def get_h_size(nn):
    try:
        h_size = [nn.dense_weights[i].shape[0] for i in range(len(nn.dense_weights))]  # Nbr of Neurons in each hidden layer
        print(f"h_size: {h_size}")
        return h_size
    except AttributeError as e:
        print(f"Error: Could not get h_size from NN model: {e}")
        return None


def loadNaps(naps_path, h_size):
    nb_layers = np.shape(h_size)[0]
    tab_naps = []
    for nap_file in sorted(glob.glob(naps_path)):
        nap = NAP()
        nap.loadNAP(nap_file, nb_layers)
        tab_naps.append(nap)
    return tab_naps

def loadNAPaths(napath_files):
    tab_napaths = []
    for path_file in sorted(glob.glob(napath_files)):
        napath = NAPath()
        napath.loadNAPath(path_file)
        tab_napaths.append(napath)
    return tab_napaths


########### Results on NAPaths: alarms, correct alarms ...######################
################################################################################

def AlarmsOneClass(nn, h_size, tab_napaths, dir_files, cur_class, rate_actives, verbos=False):
    
    actFun = nn.af
    nb_imgs = 0
    all_alarms = 0
    correct_alarms = 0 # If the model prediction is not the same as the napath prediction
    false_alarms = 0 # Here the model correctly clasifies the img, while the napath provides the wrong class
    nb_misclass = 0 # Number of imgs where the model missclasifies the img
    correct_reclassified = 0 # Here the model incorrectly classifies the img, while the napath provides the correct true class
    
    sim_per_monitor_class = {c: [] for c in range(10)}
    noise_per_monitor_class = {c: [] for c in range(10)}

    for file in tqdm(glob.glob(dir_files), desc="Processing images"):
        nb_imgs += 1
        # get the model prediction for each img
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        
        monitor = Monitor(napath_list=tab_napaths, input=file, nn_model=nn)
        alarme, napath_class, model_class, all_similarities, napath_x, all_noises = monitor.send_alarm_napath(
            h_size=h_size, cur_class=-1, rate_actives=rate_actives
            )
        
        # === Calcul de max_similarity et noise_closest à partir des listes ===
        max_similarity = max(all_similarities)
        max_indices = [i for i, s in enumerate(all_similarities) if s == max_similarity]
        
        # Bruit minimal parmi les NAPs à similarité max
        noises_of_max = [all_noises[i] for i in max_indices]
        noise_closest = min(noises_of_max)
        
        # === Stockage pour seuils OOD ===
        sim_per_monitor_class[napath_class].append(max_similarity)
        noise_per_monitor_class[napath_class].append(noise_closest)
        
        if model_class != np.argmax(y):
            warnings.warn("There is an Issue in the model predictions")
            return
        if cur_class != np.argmax(y):
            nb_misclass += 1
            
            if alarme:
                all_alarms += 1
                correct_alarms += 1
                if napath_class == cur_class:
                    correct_reclassified +=1 
                    if verbos:
                        print(f"Model Problem: False Alarm Raised for: {file}. True Class: {cur_class} | NAPath Class: {napath_class} | Model Class: {model_class}")
        else:
            if alarme:
                all_alarms += 1
                false_alarms += 1 
                if verbos:
                    print(f"NAPath Problem False Alarm Raised for: {file}. True Class: {cur_class} | Model Class: {model_class} | NAPath Class: {napath_class}")
    if all_alarms != 0:    
        rate_alarm = 1.0 * correct_alarms / all_alarms
    missed_alarms = nb_misclass - correct_alarms # The number of cases where the model should have raised an alarm but failed to do so
    correct_no_alarms = nb_imgs - nb_misclass - false_alarms # Represents cases where the model performed well by correctly not raising an alarm
    return nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms
            
def res_p_acc_alarms(nn, rate_actives, h_size, napaths_dir, data_path ="" , classes=[]):
    
    tab_napaths = loadNAPaths(napath_files = napaths_dir)
    res_all = [0] * 8
    for classe in classes:
        path_file = data_path + str(classe) + "/*.jpg"
        results = AlarmsOneClass(
            nn, h_size, tab_napaths, path_file, classe, rate_actives, verbos=False
            )
        (nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified,
         false_alarms, missed_alarms, correct_no_alarms,
         sim_dict, noise_dict) = results
        
        for k in range(len(8)):
            res_all[k] += results[k]


        print("\n" + "="*80)
        print(f"SEUILS OOD POUR LA CLASSE {classe}")
        print("="*80)

    print(f"res_all: {res_all}")
    return res_all

def res_NAPath_multiple_p(nn,tab_p_rates, h_size, napaths_dir, data_path, classes, file_save_res):
    tab_res = []
    for p_rate in tab_p_rates:
        print("Results for p = ", p_rate)
        result = res_p_acc_alarms(nn, p_rate, h_size, napaths_dir, data_path, classes)
        tab_res.append(result)
    print("\n", tab_res)
    
    with open(file_save_res, "w") as f:
        f.write("p_rate")
        for p_rate in tab_p_rates:
            f.write("," + str(p_rate))
        f.write("\n")
        
        # nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms
        col_header = ["Number Of Images", "Number of Misclassification", "All alarms", "Correct alarms", "correct reclassification","False alarms", "Missed alarms", "Correct no alarms"]
        for i in range(len(col_header)):
            f.write(col_header[i])
            for result in tab_res:
                f.write("," + str(result[i]))
            f.write("\n")
    print(f"The file is saved at: {file_save_res}")

def csv_file(nn, h_size, napaths_dir, dir_files, cur_class, rate_actives, results_file):
    
    actFun = nn.af
    tab_napaths = loadNAPaths(napath_files = napaths_dir)
    with open(results_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "Ground Truth", "Model Class", "NAPath Class", "Similarity", "Noise"])
    
    for file in tqdm(glob.glob(dir_files), desc="Processing images"):
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        
        monitor = Monitor(napath_list=tab_napaths, input=file, nn_model=nn)
        alarme, napath_class, model_class, similarity, napath_x, noises = monitor.send_alarm_napath(
            h_size=h_size, 
            cur_class=cur_class, 
            rate_actives=rate_actives
        )
        if model_class != np.argmax(y):
            warnings.warn("There is an Issue in the model predictions")
            continue
        row = [file, cur_class, model_class, napath_class, similarity, noises]
        with open(results_file, "a", newline="") as file: 
            writer = csv.writer(file)
            writer.writerow(row)

############## Results on NAP: alarms ............######################
########################################################################

def alarmsNapOneClass(nn, h_size, tab_naps, dir_files, cur_class, rate_actives):
    actFun = nn.af
    nb_imgs = 0
    all_alarms = 0
    correct_alarms = 0
    false_alarms = 0
    nb_misclass = 0
    correct_reclassified=0
    
    for file in tqdm(glob.glob(dir_files), desc="Processing images"):
        nb_imgs += 1
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        
        monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)
        alarme, nap_class, model_class, similarity, nap_x, noises = monitor.send_NAP_alarm(h_size, cur_class, rate_actives=rate_actives)
        
        if model_class != np.argmax(y):
            warnings.warn("There is an Issue in the model predictions")
            return
        
        if cur_class != np.argmax(y):
            nb_misclass+=1
            
            if alarme:
                all_alarms +=1
                correct_alarms +=1
                
                if nap_class == cur_class:
                    correct_reclassified +=1
        else:
            if alarme:
                all_alarms +=1
                false_alarms +=1

    if all_alarms != 0:    
        rate_alarm = 1.0 * correct_alarms / all_alarms
    missed_alarms = nb_misclass-correct_alarms
    correct_no_alarms = nb_imgs-nb_misclass-false_alarms
    return nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms

def res_NAP_p_acc_alarms(nn, h_size, rate_actives, naps_dir, data_path="", classes=[0, 1, 3]):
    
    tab_naps = loadNaps(naps_path=naps_dir, h_size=h_size)
    res_all = [0] * 8
    for classe in classes:
        path_file = data_path + str(classe) + "/*.jpg"
        nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms = alarmsNapOneClass(
            nn, h_size, tab_naps, path_file, classe, rate_actives
        )
        results =(nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms)
        for k in range(len(results)):
            res_all[k]+=results[k]
    print(f"res_all: {res_all}")
    return res_all

def res_NAP_multiple_p(nn, h_size, naps_dir, tab_p_rates, data_path, file_save_res, classes):
    tab_res = []
    for p_rate in tab_p_rates:
        print("Resuslts for p = ", p_rate)
        res_all = res_NAP_p_acc_alarms(nn, h_size, p_rate, naps_dir, data_path, classes)
        tab_res.append(res_all)
        
    print(f"\ntab results: {tab_res}")
    row_header = "p_rate;"+";".join([str(p_rate) for p_rate in tab_p_rates])
    with open(file_save_res, "w") as f:
        f.write("p_rate")
        for p_rate in tab_p_rates:
            f.write("," + str(p_rate))
        f.write("\n")
        # nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms
        col_header = ["Number Of Images", "Number of Misclassification", "All alarms", "Correct alarms", "correct reclassification","False alarms", "Missed alarms", "Correct no alarms"]
        for i in range(len(col_header)):
            f.write(col_header[i])
            for result in tab_res:
                f.write("," + str(result[i]))
            f.write("\n")
    print(f"The file is saved at: {file_save_res}")

def NapCsvFile(nn, h_size, naps_dir, dir_files, cur_class, rate_actives, results_file):
    
    actFun = nn.af
    tab_naps = loadNaps(naps_path=naps_dir, h_size=h_size)
    
    with open(results_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "Ground Truth", "Model Class", "NAPath Class", "Similarity", "Noise"])
    
    for file in tqdm(glob.glob(dir_files), desc="Processing images"):
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        
        monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)
        alarme, nap_class, model_class, similarity, nap_x, noises = monitor.send_NAP_alarm(
            h_size, cur_class, rate_actives=rate_actives
            )
        
        if model_class != np.argmax(y):
            warnings.warn("There is an Issue in the model predictions")
            continue
         
        row = [file, cur_class, model_class, nap_class, similarity, noises]
        with open(results_file, "a", newline="") as file: 
            writer = csv.writer(file)
            writer.writerow(row)
    print(f"The file is saved at {results_file}")
    
########## NAP Using The Last Layer ######################

def alarms_last_layer_nap_one_class(nn, h_size, tab_naps, dir_files, cur_class, rate_actives):
    actFun = nn.af
    nb_imgs = 0
    all_alarms = 0
    correct_alarms = 0
    false_alarms = 0
    nb_misclass = 0
    correct_reclassified=0

    for file in tqdm(glob.glob(dir_files), desc="Processing images"):
        nb_imgs += 1
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        
        monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)
        alarme, nap_class, model_class, similarity, nap_x, noises = monitor.send_NAP_last_layer_alarm(h_size, cur_class, rate_actives=rate_actives)
        max_similarity_indices = [i for i, x in enumerate(similarity) if x == max(similarity)]
        
        if model_class != np.argmax(y):
            warnings.warn("There is an Issue in the model predictions")
            return
        
        if cur_class != np.argmax(y):
            nb_misclass+=1
            if alarme:
                all_alarms +=1
                correct_alarms +=1
                if nap_class == cur_class:
                    correct_reclassified +=1
        else:
            if alarme:
                all_alarms +=1
                false_alarms +=1
    if all_alarms != 0:    
        rate_alarm = 1.0 * correct_alarms / all_alarms
    missed_alarms = nb_misclass-correct_alarms
    correct_no_alarms = nb_imgs-nb_misclass-false_alarms
    return nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms

def res_NAP_last_layer_p_acc_alarms(nn, h_size, rate_actives, naps_dir, data_path="", classes=[0, 1, 3]):
    
    tab_naps = loadNaps(naps_path=naps_dir, h_size=h_size)
    res_all = [0] * 8
    for classe in classes:
        path_file = data_path + str(classe) + "/*.jpg"
        nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms = alarms_last_layer_nap_one_class(
            nn, h_size, tab_naps, path_file, classe, rate_actives
        )
        results =(nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms)
        
        for k in range(len(results)):
            res_all[k]+=results[k]
    print(f"res_all: {res_all}")
    return res_all

def res_NAP_last_layer_multiple_p(nn, h_size, naps_dir, tab_p_rates, data_path, file_save_res, classes):
        
    tab_res = []
    for p_rate in tab_p_rates:
        print("Resuslts for p = ", p_rate)
        res_all = res_NAP_last_layer_p_acc_alarms(nn, h_size, p_rate, naps_dir, data_path, classes)
        tab_res.append(res_all)
        
    print(f"\ntab results: {tab_res}")
    row_header = "p_rate;"+";".join([str(p_rate) for p_rate in tab_p_rates])
    with open(file_save_res, "w") as f:
        f.write("p_rate")
        for p_rate in tab_p_rates:
            f.write("," + str(p_rate))
        f.write("\n")
        # nb_imgs, nb_misclass, all_alarms, correct_alarms, correct_reclassified, false_alarms, missed_alarms, correct_no_alarms
        col_header = ["Number Of Images", "Number of Misclassification", "All alarms", "Correct alarms", "correct reclassification","False alarms", "Missed alarms", "Correct no alarms"]
        for i in range(len(col_header)):
            f.write(col_header[i])
            for result in tab_res:
                f.write("," + str(result[i]))
            f.write("\n")
    print(f"The file is saved at: {file_save_res}")

def nap_last_layer_CsvFile(nn, h_size, naps_dir, dir_files, cur_class, rate_actives, results_file):
    
    actFun = nn.af
    tab_naps = loadNaps(naps_path=naps_dir, h_size=h_size)

    with open(results_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "Ground Truth", "Model Class", "NAPath Class", "Similarity", "Noise"])
    
    for file in tqdm(glob.glob(dir_files), desc="Processing images"):
        x = image_processing(file)
        with torch.no_grad():
            y = nn.feedforward(x, actFun)
        monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)

        alarme, nap_class, model_class, similarity, nap_x, noises = monitor.send_NAP_last_layer_alarm(
            h_size, cur_class, rate_actives=rate_actives
            )
        
        if model_class != np.argmax(y):
            warnings.warn("There is an Issue in the model predictions")
            continue
        row = [file, cur_class, model_class, nap_class, similarity, noises]
        with open(results_file, "a", newline="") as file: 
            writer = csv.writer(file)
            writer.writerow(row)
    print(f"The file is saved at {results_file}")

