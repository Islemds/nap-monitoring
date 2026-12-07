import os
import sys
import csv
import time
import argparse
import traceback

import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(BASE_DIR, "Datasets-Full")
RESULTS = os.path.join(BASE_DIR, "Results")


ARCH_SETTINGS = {
    "cnn": {"folder": "CNN"},
    "vgg": {"folder": "VGG"},
}

CONFIGS = {
    ("cnn", "ind"): {
        "delta_values": [0.8, 0.85, 0.9, 0.95, 1.0],
        "tab_p_rates": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "onnx_file": f"{DATASETS}/IND/data_mnist/NN_models/mnist_model.onnx",
        "data_path": f"{DATASETS}/IND/data_mnist/data/train/",
        "test_data_path": f"{DATASETS}/IND/data_mnist/data/test/",
        "root": f"{RESULTS}/IND/results_mnistCNN",
        "classes": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    },
    ("cnn", "ood"): {
        "delta_values": [0.95],
        "tab_p_rates": [0.8],
        "onnx_file": f"{DATASETS}/OOD/data_mnist/NN_models/mnist_cnn_model.onnx",
        "data_path": f"{DATASETS}/OOD/data_mnist/data/train/",
        "test_data_path": f"{DATASETS}/OOD/data_mnist/data/test/",
        "val_data_path": f"{DATASETS}/OOD/data_mnist/data/val/",
        "ood_data_path": f"{DATASETS}/OOD/data_fashion_mnist/data/test",
        "root": f"{RESULTS}/OOD/results_mnist",
        "classes": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    },
    ("vgg", "ind"): {
        "delta_values": [0.8, 0.85, 0.9, 0.95, 1.0],
        "tab_p_rates": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "onnx_file": f"{DATASETS}/IND/data_cifar/NN_models/vgg16_512.onnx",
        "data_path": f"{DATASETS}/IND/data_cifar/data/train/",
        "test_data_path": f"{DATASETS}/IND/data_cifar/data/test/",
        "root": f"{RESULTS}/IND/results_cifarVGG",
        "classes": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    },
    ("vgg", "ood"): {
        "delta_values": [0.9],
        "tab_p_rates": [0.1],
        "onnx_file": f"{DATASETS}/OOD/data_cifar/NN_models/cifar_model.onnx",
        "data_path": f"{DATASETS}/OOD/data_cifar/data/train/",
        "test_data_path": f"{DATASETS}/OOD/data_cifar/data/test/",
        "val_data_path": f"{DATASETS}/OOD/data_cifar/data/val/",
        "ood_data_path": f"{DATASETS}/OOD/data_svhn/data/test",
        "root": f"{RESULTS}/OOD/results_cifar",
        "classes": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    },
}


def load_modules(arch):
    global res, NAP, naping, napathing
    global compute_nap_thresholds, compute_nap_last_layer_thresholds, compute_napath_thresholds
    global run_binary_evaluation

    arch_dir = os.path.join(BASE_DIR, ARCH_SETTINGS[arch]["folder"])
    if not os.path.isdir(arch_dir):
        raise FileNotFoundError(f"Dossier introuvable : {arch_dir}")

    sys.path.insert(0, arch_dir)  # Search for modules in CNN/ or VGG/ first
    os.chdir(arch_dir)            # Set the working directory to CNN/ or VGG/

    import results as res
    from nap import NAP
    from utils import (naping, napathing,
                       compute_nap_thresholds,
                       compute_nap_last_layer_thresholds,
                       compute_napath_thresholds)
    from eval_nap_ood import run_binary_evaluation   


def load_neural_network(onnx_file):
    nn = NAP.get_NN_ONNX(onnx_file, actFun="relu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device used: {device}")
    nn = nn.to(device)
    nn.eval()

    h_size = res.get_h_size(nn)
    print(f"\033[92mNeural network loaded successfully from: {onnx_file}\033[0m")
    print(f"Hidden layer size: {h_size}")

    return nn, h_size


def build_monitors(nn, approche, cfg, delta_values):
    # approche = "nap" ou "napath"
    root = cfg["root"]

    if approche == "nap":
        time_dir = f"{root}/res/Time/NAP/"
    else:
        time_dir = f"{root}/res/Time/NAPath/"
    os.makedirs(time_dir, exist_ok=True)

    for delta in delta_values:
        print(f"\n{'*'*60}")
        print(f"Processing {approche.upper()} with delta = {delta}")
        print(f"{'*'*60}")

        csv_time_file = f"{time_dir}train_execution_times_delta_{delta}.csv"

        try:
            with open(csv_time_file, "w", newline="") as file:
                csv.writer(file).writerow(["Class", "Execution Time (sec)", "Execution Time (min)"])
            print(f"\033[92mCreated timing file: {csv_time_file}\033[0m")
        except Exception as e:
            print(f"\033[91mError creating CSV file: {e}\033[0m")
            continue

        for classe in cfg["classes"]:
            print(f"\n{'-'*40}")
            print(f"Processing Class {classe}")
            print(f"{'-'*40}")

            start_time = time.perf_counter()

            try:
                if approche == "nap":
                    naping(nn, delta=delta, data_path=cfg["data_path"], cur_class=classe,
                           path_naps=f"{root}/NAPs/", sample_size=-1)
                else:
                    napathing(nn, delta=delta, data_path=cfg["data_path"], cur_class=classe,
                              path_napaths=f"{root}/NAPaths/", sample_size=-1)

                execution_time_sec = time.perf_counter() - start_time
                execution_time_min = execution_time_sec / 60

                with open(csv_time_file, "a", newline="") as file:
                    csv.writer(file).writerow([
                        classe,
                        format(execution_time_sec, ".3f"),
                        format(execution_time_min, ".3f")
                    ])

                print(f"\033[92mClass {classe} completed in {format(execution_time_sec, '.3f')} seconds ({format(execution_time_min, '.3f')} min)\033[0m")

            except Exception as e:
                print(f"\033[91mError processing class {classe}: {e}\033[0m")
                continue


def run_ind_analysis(nn, h_size, cfg, delta_values, tab_p_rates):
    root = cfg["root"]
    classes = cfg["classes"]
    test_data_path = cfg["test_data_path"]

    os.makedirs(f"{root}/res/alarms/", exist_ok=True)

    for delta in delta_values:
        print(f"\n{'*'*60}")
        print(f"Alarm analysis for delta = {delta}")
        print(f"{'*'*60}")

        naps_dir = f"{root}/NAPs/NAPs_{delta}/*"
        napaths_dir = f"{root}/NAPaths/NAPaths_{delta}/*"

        file_nap = f"{root}/res/alarms/NAP_res_multi_p_delta_{delta}.csv"
        file_nap_last_layer = f"{root}/res/alarms/NAP_Last_Layer_res_multi_p_delta_{delta}.csv"
        file_napath = f"{root}/res/alarms/NAPath_res_multi_p_delta_{delta}.csv"

        # NAP
        print("\nNAP")
        try:
            res.res_NAP_multiple_p(nn, h_size, naps_dir, tab_p_rates, test_data_path, file_nap, classes)
            print("\033[92mNAP alarm analysis completed\033[0m")
        except Exception as e:
            print(f"\033[91mError in NAP alarm analysis: {e}\033[0m")

        # NAP last layer
        print("\nNAP Last Layer")
        try:
            res.res_NAP_last_layer_multiple_p(nn, h_size, naps_dir, tab_p_rates, test_data_path, file_nap_last_layer, classes)
            print("\033[92mNAP Last Layer alarm analysis completed\033[0m")
        except Exception as e:
            print(f"\033[91mError in NAP Last Layer alarm analysis: {e}\033[0m")

        # NAPath
        print("\nNAPath")
        try:
            res.res_NAPath_multiple_p(nn, tab_p_rates, h_size, napaths_dir, test_data_path, classes, file_napath)
            print("\033[92mNAPath alarm analysis completed\033[0m")
        except Exception as e:
            print(f"\033[91mError in NAPath alarm analysis: {e}\033[0m")


def run_ood_analysis(nn, h_size, cfg, delta_values, tab_p_rates):
    root = cfg["root"]
    classes = cfg["classes"]
    val_data_path = cfg["val_data_path"]
    file_threshold_dir = f"{root}/res/threshold"
    ood_output_results = f"{root}/res/eval"

    os.makedirs(ood_output_results, exist_ok=True)

    # Compute the thresholds on the validation set
    thresholds = [
        ("NAP", compute_nap_thresholds, "NAPs", "Naps"),
        ("NAP LAST LAYER", compute_nap_last_layer_thresholds, "NAPs", "Naps_LastLayer"),
        ("NAPath", compute_napath_thresholds, "NAPaths", "NAPaths"),
    ]

    for name, func, monitor_folder, out_folder in thresholds:
        print(f"\nTHRESHOLD COMPUTATION - {name}")
        output_dir = os.path.join(file_threshold_dir, out_folder)
        os.makedirs(output_dir, exist_ok=True)

        for delta in delta_values:
            print(f"\n{'*'*60}")
            print(f"{name} Threshold Computation for delta = {delta}")
            print(f"{'*'*60}")

            monitor_dir = f"{root}/{monitor_folder}/{monitor_folder}_{delta}/*"

            try:
                func(nn, delta, h_size, monitor_dir, tab_p_rates, val_data_path, classes, output_dir)
                print(f"\033[92m{name} threshold computation completed\033[0m")
            except Exception as e:
                print(f"\033[91mError in {name} threshold computation: {e}\033[0m")
                traceback.print_exc()

    # evaluation binaire IND vs OOD
    print("\nBINARY OOD EVALUATION")

    eval_configs = [
        ("NAP", "nap", "NAPs", "Naps"),
        ("NAP LAST LAYER", "nap_last_layer", "NAPs", "Naps_LastLayer"),
        ("NAPATH", "napath", "NAPaths", "NAPaths"),
    ]

    for label, monitor_type, monitor_folder, threshold_folder in eval_configs:
        for delta in delta_values:
            print(f"\n{'*'*60}")
            print(f"{label} Binary OOD Evaluation for delta = {delta}")
            print(f"{'*'*60}")

            monitor_dir = f"{root}/{monitor_folder}/{monitor_folder}_{delta}/*"
            threshold_dir = os.path.join(file_threshold_dir, threshold_folder)
            output_csv = os.path.join(ood_output_results, f"eval_{monitor_type}_d{delta}.csv")

            try:
                run_binary_evaluation(
                    monitor_type=monitor_type,
                    nn=nn,
                    h_size=h_size,
                    monitor_dir=monitor_dir,
                    threshold_dir=threshold_dir,
                    ind_path=cfg["test_data_path"],
                    ood_path=cfg["ood_data_path"],
                    output_csv=output_csv,
                    p_rates=tab_p_rates,
                    delta=delta,
                )
                print(f"\033[92m{label} binary OOD evaluation completed for delta = {delta}\033[0m")
            except Exception as e:
                print(f"\033[91mError in {label} binary OOD evaluation: {e}\033[0m")


def main(arch, mode, build_nap=False, build_napath=False, build=False):
    if (arch, mode) not in CONFIGS:
        raise ValueError(f"Config inconnue : {arch} / {mode}")

    cfg = CONFIGS[(arch, mode)]
    delta_values = cfg["delta_values"]
    tab_p_rates = cfg["tab_p_rates"]
    print(cfg)

    load_modules(arch)

    print("INITIALIZING NEURAL NETWORK")
    try:
        nn, h_size = load_neural_network(cfg["onnx_file"])
    except Exception as e:
        print(f"\033[91mError loading neural network: {e}\033[0m")
        return

    if build or build_nap:
        print("\nPHASE I: NAP BUILDING")
        build_monitors(nn, "nap", cfg, delta_values)

    if build or build_napath:
        print("\nPHASE II: NAPATH BUILDING")
        build_monitors(nn, "napath", cfg, delta_values)

    if mode == "ind":
        run_ind_analysis(nn, h_size, cfg, delta_values, tab_p_rates)
    else:
        run_ood_analysis(nn, h_size, cfg, delta_values, tab_p_rates)

    print("\nALL PROCESSING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["cnn", "vgg"], default="cnn", help="réseau de neurones : cnn (MNIST) ou vgg (CIFAR)")
    parser.add_argument("--mode", choices=["ind", "ood"], default="ind", help="analyse : ind (alarmes) ou ood (détection hors distribution)")
    parser.add_argument("--build-nap", action="store_true", help="construire les NAPs avant l'analyse")
    parser.add_argument("--build-napath", action="store_true", help="construire les NAPaths avant l'analyse")
    parser.add_argument("--build", action="store_true", help="construire les NAPs et les NAPaths avant l'analyse")
    args = parser.parse_args()

    main(args.arch, args.mode, args.build_nap, args.build_napath, args.build)