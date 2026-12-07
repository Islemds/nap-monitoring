import glob
import os
import warnings
import time
import csv
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from scipy.spatial import distance
from nap import NAP
import results
from itertools import product

from napath import NAPath

import NAP_testing_functions as tst

from helpers import AFs
import numpy as np

from monitoring import Monitor
import results as res


def napathing(nn, delta, data_path, cur_class, path_napaths, sample_size=-1, outputfile=None):
    """
    Build and save NAPath for a given class and delta value.
    
    Args:
        nn: Neural network model
        delta: Delta parameter for NAPath building
        data_path: Path to the data directory
        cur_class: Current class being processed
        path_napaths: Path to save NAPath files
        sample_size: Sample size (default: -1 for all samples)
        outputfile: Output file path (optional)
    """
    file_extension = "*.jpg"
    class_data_path = os.path.join(data_path, f"{cur_class}/{file_extension}")
    
    print(f"\n{'='*60}")
    print(f"Processing class '{cur_class}' with delta = {delta}")
    print(f"Data path: {class_data_path}")
    print(f"{'='*60}")
    
    print("\n[Step 1] Building Neural Network model...")
    actFun = nn.af
    h_size = results.get_h_size(nn)
    
    try:
        print("\n[Step 2] Building NAPath...")
        
        # Create and build NAPath object
        napath = NAPath()
        napath.build_napath(
            nn, h_size, delta=delta, data_path=class_data_path, 
            sample_size=sample_size, classe=cur_class, verbos=False
        )
        
        print("\n\033[92mNAPath built successfully\033[0m")
        print(f"Class: {napath.classe}")
        print(f"Data size: {napath.data_size}")
        print(f"Data path: {napath.data_path}")
        print(f"Delta: {napath.delta}")
        
        print("\n[Step 3] Saving NAPath...")
        folder_name = os.path.join(path_napaths, f"NAPaths_{delta}/")
        
        try:
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)
                print(f"\033[92mCreated directory: {folder_name}\033[0m")
        except OSError as e:
            print(f"\033[91mError creating directory {folder_name}: {e}\033[0m")
            
        napath.save_napath(dir_root=folder_name)
        print("\033[92mNAPath saved successfully\033[0m")
        
    except Exception as e:
        print(f"\033[91mError occurred while building NAPath: {e}\033[0m")
    
    print(f"\n{'='*60}")


def naping(nn, delta, data_path, cur_class, path_naps, sample_size=-1, outputfile=None):
    """
    Build and save NAP for a given class and delta value.
    
    Args:
        nn: Neural network model
        delta: 
        data_path: Path to the data directory
        cur_class: Current class being processed
        path_naps: Path to save NAP files
        sample_size: Sample size (default: -1 for all samples)
        outputfile: Output file path (optional)
    """
    file_extension = "*.jpg"
    class_data_path = os.path.join(data_path, f"{cur_class}/{file_extension}")
    
    print(f"\n{'='*60}")
    print(f"Processing class '{cur_class}' with delta = {delta}")
    print(f"Data path: {class_data_path}")
    print(f"{'='*60}")
    
    print("\n[Step 1] Building Neural Network model...")
    h_size = results.get_h_size(nn)
    
    try:
        print("\n[Step 2] Building NAP...")
        
        # Create and build NAP object
        nap = NAP()
        nap.build_nap(
            nn, h_size, delta=delta, data_path=class_data_path, 
            sample_size=sample_size, classe=cur_class
        )
        
        print("\n\033[92mNAP built successfully\033[0m")
        print(f"Class: {nap.classe}")
        print(f"Data size: {nap.data_size}")
        print(f"Data path: {nap.data_path}")
        print(f"Delta: {nap.delta}")
        
        print("\n[Step 3] Saving NAP...")
        folder_name = os.path.join(path_naps, f"NAPs_{delta}/")
        
        try:
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)
                print(f"\033[92mCreated directory: {folder_name}\033[0m")
        except OSError as e:
            print(f"\033[91mError creating directory {folder_name}: {e}\033[0m")
            
        nap.save_nap(dir_root=folder_name)
        print("\033[92mNAP saved successfully\033[0m")
        
    except Exception as e:
        print(f"\033[91mError occurred while building NAP: {e}\033[0m")
    
    print(f"\n{'='*60}")



def compute_nap_thresholds(nn, delta: float, h_size: int, naps_dir: str, tab_p_rates: list, data_path: str, classes: list, output_dir: str,):
    """
    Calcule les seuils de similarité (5e percentile) et de bruit (95e percentile) par classe.
    """
    tab_naps = res.loadNaps(naps_path=naps_dir, h_size=h_size)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for p_rate in tab_p_rates:
        print(f"\nCALCUL DES SEUILS POUR p_rate = {p_rate}\n")

        for classe in classes:
            image_files = sorted(glob.glob(str(Path(data_path) / str(classe) / "*.jpg")))
            sim_per_class = {c: [] for c in range(10)}
            noise_per_class = {c: [] for c in range(10)}

            for file in tqdm(image_files, desc=f"p={p_rate} | Classe {classe}"):
                monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)
                _, nap_class, _, all_similarities, _, all_noises = monitor.send_NAP_alarm(h_size, cur_class=-1, rate_actives=p_rate)

                max_sim = max(all_similarities)
                max_indices = [i for i, s in enumerate(all_similarities) if s == max_sim]
                noise_closest = min(all_noises[i] for i in max_indices)

                sim_per_class[nap_class].append(max_sim)
                noise_per_class[nap_class].append(noise_closest)

            # save the threholds for the current class
            seuil_filename = out_path / f"Threshold_P_rate{p_rate}_delta_{delta}_C_{classe}.csv"
            total_traitees = 0

            print(f"SEUILS OOD POUR LA CLASSE {classe} (p_rate={p_rate})")

            with open(seuil_filename, "w", encoding="utf-8") as f:
                f.write("classe_closest,nb_images,sim_moyenne,sim_5e_percentile,noise_moyenne,noise_95e_percentile\n")

                for c in range(10):
                    sims = np.array(sim_per_class[c])
                    noises = np.array(noise_per_class[c])

                    if len(sims) == 0:
                        continue

                    total_traitees += len(sims)
                    sim_5p = np.percentile(sims, 5)
                    noise_95p = np.percentile(noises, 95)

                    print(
                        f"Closest NAP classe {c} : {len(sims):4d} images | "
                        f"sim_moy={sims.mean():.3f} (seuil 5%={sim_5p:.3f}) | "
                        f"noise_moy={noises.mean():.3f} (seuil 95%={noise_95p:.3f})"
                    )
                    f.write(f"{c},{len(sims)},{sims.mean():.3f},{sim_5p:.3f},{noises.mean():.3f},{noise_95p:.3f}\n")

            print(f"Fichier sauvegardé : {seuil_filename}\n")

def compute_nap_last_layer_thresholds(nn, delta: float, h_size: int, naps_dir: str, tab_p_rates: list, data_path: str, classes: list, output_dir: str,):
    """
    Calcule les seuils de similarité (5e percentile) et de bruit (95e percentile) par classe.
    """
    tab_naps = res.loadNaps(naps_path=naps_dir, h_size=h_size)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for p_rate in tab_p_rates:
        print(f"\nCALCUL DES SEUILS POUR p_rate = {p_rate}\n")

        for classe in classes:
            image_files = sorted(glob.glob(str(Path(data_path) / str(classe) / "*.jpg")))
            sim_per_class = {c: [] for c in range(10)}
            noise_per_class = {c: [] for c in range(10)}

            for file in tqdm(image_files, desc=f"p={p_rate} | Classe {classe}"):
                monitor = Monitor(nap_list=tab_naps, input=file, nn_model=nn)
                _, nap_class, _, all_similarities, _, all_noises = monitor.send_NAP_alarm(h_size, cur_class=-1, rate_actives=p_rate)

                max_sim = max(all_similarities)
                max_indices = [i for i, s in enumerate(all_similarities) if s == max_sim]
                noise_closest = min(all_noises[i] for i in max_indices)

                sim_per_class[nap_class].append(max_sim)
                noise_per_class[nap_class].append(noise_closest)

            # save the threholds for the current class
            seuil_filename = out_path / f"Threshold_P_rate{p_rate}_delta_{delta}_C_{classe}.csv"
            total_traitees = 0

            print(f"SEUILS OOD POUR LA CLASSE {classe} (p_rate={p_rate})")

            with open(seuil_filename, "w", encoding="utf-8") as f:
                f.write("classe_closest,nb_images,sim_moyenne,sim_5e_percentile,noise_moyenne,noise_95e_percentile\n")

                for c in range(10):
                    sims = np.array(sim_per_class[c])
                    noises = np.array(noise_per_class[c])

                    if len(sims) == 0:
                        continue

                    total_traitees += len(sims)
                    sim_5p = np.percentile(sims, 5)
                    noise_95p = np.percentile(noises, 95)

                    print(
                        f"Closest NAP Last Layer classe {c} : {len(sims):4d} images | "
                        f"sim_moy={sims.mean():.3f} (seuil 5%={sim_5p:.3f}) | "
                        f"noise_moy={noises.mean():.3f} (seuil 95%={noise_95p:.3f})"
                    )
                    f.write(f"{c},{len(sims)},{sims.mean():.3f},{sim_5p:.3f},{noises.mean():.3f},{noise_95p:.3f}\n")

            print(f"Fichier sauvegardé : {seuil_filename}\n")



def compute_napath_thresholds(nn, delta: float, h_size: int, napaths_dir: str, tab_p_rates: list, data_path: str, classes: list, output_dir: str,):
    """
    Calcule les seuils de similarité (5e percentile) et de bruit (95e percentile) par classe.
    """
    tab_napaths = res.loadNAPaths(napath_files=napaths_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for p_rate in tab_p_rates:
        print(f"\nCALCUL DES SEUILS POUR p_rate = {p_rate}\n")

        for classe in classes:
            image_files = sorted(glob.glob(str(Path(data_path) / str(classe) / "*.jpg")))
            sim_per_class = {c: [] for c in range(10)}
            noise_per_class = {c: [] for c in range(10)}

            for file in tqdm(image_files, desc=f"p={p_rate} | Classe {classe}"):
                monitor = Monitor(napath_list=tab_napaths, input=file, nn_model=nn)
                _, napath_class, _, all_similarities, _, all_noises = monitor.send_alarm_napath(h_size, cur_class=-1, rate_actives=p_rate)

                max_sim = max(all_similarities)
                max_indices = [i for i, s in enumerate(all_similarities) if s == max_sim]
                noise_closest = min(all_noises[i] for i in max_indices)

                sim_per_class[napath_class].append(max_sim)
                noise_per_class[napath_class].append(noise_closest)

            # save the threholds for the current class
            seuil_filename = out_path / f"Threshold_P_rate{p_rate}_delta_{delta}_C_{classe}.csv"
            total_traitees = 0

            print(f"SEUILS OOD POUR LA CLASSE {classe} (p_rate={p_rate})")

            with open(seuil_filename, "w", encoding="utf-8") as f:
                f.write("classe_closest,nb_images,sim_moyenne,sim_5e_percentile,noise_moyenne,noise_95e_percentile\n")

                for c in range(10):
                    sims = np.array(sim_per_class[c])
                    noises = np.array(noise_per_class[c])

                    if len(sims) == 0:
                        continue

                    total_traitees += len(sims)
                    sim_5p = np.percentile(sims, 5)
                    noise_95p = np.percentile(noises, 95)

                    print(
                        f"Closest NAPath classe {c} : {len(sims):4d} images | "
                        f"sim_moy={sims.mean():.3f} (seuil 5%={sim_5p:.3f}) | "
                        f"noise_moy={noises.mean():.3f} (seuil 95%={noise_95p:.3f})"
                    )
                    f.write(f"{c},{len(sims)},{sims.mean():.3f},{sim_5p:.3f},{noises.mean():.3f},{noise_95p:.3f}\n")

            print(f"Fichier sauvegardé : {seuil_filename}\n")