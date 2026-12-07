import math
import warnings
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

import results as res
from monitoring import Monitor
from nap import NAP


def load_thresholds(threshold_dir, p_rate, delta, num_classes=10):
    """Charge les seuils de similarité et de bruit par classe."""
    sim_thresholds = {}
    noise_thresholds = {}

    for class_id in range(num_classes):
        csv_path = Path(threshold_dir) / f"Threshold_P_rate{p_rate}_delta_{delta}_C_{class_id}.csv"
        if not csv_path.exists():
            print(f"Fichier introuvable : {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        matching_rows = df[df["classe_closest"] == class_id]

        if not matching_rows.empty:
            row = matching_rows.iloc[0]
            sim_thresholds[class_id] = float(row["sim_5e_percentile"])
            noise_thresholds[class_id] = float(row["noise_95e_percentile"])

    return sim_thresholds, noise_thresholds


def predict_ood(monitor_type, image_path, nn, h_size, monitors, p_rate, th_sim, th_noise):
    """Évalue une image et retourne (is_ood, classe_prédite)."""
    if monitor_type == "napath":
        monitor = Monitor(napath_list=monitors, input=str(image_path), nn_model=nn)
        _, _, _, similarities, _, noises = monitor.send_alarm_napath(h_size=h_size, cur_class=-1, rate_actives=p_rate)
    elif monitor_type == "nap":
        monitor = Monitor(nap_list=monitors, input=str(image_path), nn_model=nn)
        _, _, _, similarities, _, noises = monitor.send_NAP_alarm(h_size, cur_class=-1, rate_actives=p_rate)
    elif monitor_type == "nap_last_layer":
        monitor = Monitor(nap_list=monitors, input=str(image_path), nn_model=nn)
        _, _, _, similarities, _, noises = monitor.send_NAP_last_layer_alarm(h_size, cur_class=-1, rate_actives=p_rate)
    else:
        raise ValueError(f"Type de moniteur inconnu : {monitor_type}")

    max_sim = max(similarities)
    best_indices = [i for i, sim in enumerate(similarities) if sim == max_sim]

    if monitor_type == "napath":
        best_idx = min(best_indices, key=lambda i: noises[i])
        predicted_class = monitors[best_idx].classe
        closest_noise = noises[best_idx]
    else:
        predicted_class = best_indices[0]
        closest_noise = min(noises[i] for i in best_indices)

    is_ood = (max_sim < th_sim) or (closest_noise > th_noise)
    return is_ood, predicted_class


def compute_metrics(tp, tn, fp, fn):
    """Calcule les métriques de classification binaire à partir de la matrice de confusion."""
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else None
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    specificity = tn / (tn + fp) if (tn + fp) else None
    fpr = fp / (fp + tn) if (fp + tn) else None

    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None

    mcc_denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denominator if mcc_denominator > 0 else None

    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "Accuracy": accuracy,
            "Precision": precision, "Recall": recall, "F1_score": f1, "Specificity": specificity, "FPR": fpr, "MCC": mcc,
    }


def evaluate_dataset(dataset_path, is_ood_dataset, monitor_type, nn, h_size, monitors, p_rate, sim_th, noise_th, num_classes):
    """Parcourt toutes les classes d'un dossier (IND ou OOD) et compte les prédictions."""
    counts = {"total": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0, "ind_rejected": 0, "ind_misclassified": 0}
    label = "OOD" if is_ood_dataset else "IND"

    for class_id in range(num_classes):
        if class_id not in sim_th or class_id not in noise_th:
            warnings.warn(f"Seuil manquant pour la classe {class_id} ({label})")

        threshold_sim = sim_th.get(class_id, 1.0)
        threshold_noise = noise_th.get(class_id, 0.0)

        images = sorted((Path(dataset_path) / str(class_id)).glob("*.jpg"))
        print(f"{label} - Classe {class_id} : {len(images)} images")

        for img_path in tqdm(images, desc=f"{label} classe {class_id}", leave=False):
            counts["total"] += 1
            pred_ood, pred_class = predict_ood(monitor_type, img_path, nn, h_size, monitors, p_rate, threshold_sim, threshold_noise)

            if is_ood_dataset:
                if pred_ood:
                    counts["tp"] += 1
                else:
                    counts["fn"] += 1
            else:
                if pred_ood:
                    counts["fp"] += 1
                    counts["ind_rejected"] += 1
                elif pred_class == class_id:
                    counts["tn"] += 1
                else:
                    counts["fp"] += 1
                    counts["ind_misclassified"] += 1

    return counts


def run_binary_evaluation( monitor_type, nn, h_size, monitor_dir, threshold_dir,
    ind_path, ood_path, output_csv, p_rates, delta, num_classes=10
):
    print(f"\n{'=' * 80}")
    print(f"ÉVALUATION BINAIRE IND vs OOD — {monitor_type.upper()} — delta = {delta}")
    print("=" * 80)

    if monitor_type == "napath":
        monitors = res.loadNAPaths(napath_files=monitor_dir)
    else:
        monitors = res.loadNaps(naps_path=monitor_dir, h_size=h_size)

    print(f"{len(monitors)} moniteurs chargés.\n")
    results_rows = []

    for p_rate in p_rates:
        print(f"\n{'-' * 60}\nrate_actives = {p_rate}\n{'-' * 60}")
        sim_th, noise_th = load_thresholds(threshold_dir, p_rate, delta, num_classes)

        print("\n[1/2] Évaluation sur OOD...")
        ood = evaluate_dataset(ood_path, True, monitor_type, nn, h_size, monitors, p_rate, sim_th, noise_th, num_classes)

        print("\n[2/2] Évaluation sur IND...")
        ind = evaluate_dataset(ind_path, False, monitor_type, nn, h_size, monitors, p_rate, sim_th, noise_th, num_classes)

        row = {
            "monitor_type": monitor_type, "delta": delta, "p_rate": p_rate,
            "total_IND": ind["total"], "total_OOD": ood["total"],
            "nb_images_ood": ood["total"], "nb_images_ood_bien_detectees_comme_ood": ood["tp"], "nb_images_ood_non_detectees_comme_ood": ood["fn"],
            "nb_images_ind": ind["total"], "nb_images_ind_bien_detectees_comme_ind": ind["tn"], "nb_images_ind_non_detectees_comme_ind": ind["fp"],
            "nb_images_ind_rejetees_comme_ood": ind["ind_rejected"], "nb_images_ind_acceptees_mais_mal_classees": ind["ind_misclassified"],
            **compute_metrics(ood["tp"], ind["tn"], ind["fp"], ood["fn"]),
        }
        results_rows.append(row)

        print("\nRésultats :")
        for key, val in row.items():
            print(f"  {key}: {val}")

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results_rows).to_csv(out_path, index=False)
    print(f"\nCSV sauvegardé : {out_path}")


# if __name__ == "__main__":
#     onnx_file = "./data_mnist/NN_models/mnist_cnn_model.onnx"
#     ind_test_path = "./data_mnist/data/test/"
#     ood_test_path = "./OOD/data_fashion_mnist/data/test/"
#     output_dir = Path("./OOD/results_binary_eval")

#     configs = [
#         ("nap", "./results_mnistCNN/NAPs/NAPs_", "./results_mnistCNN/res/threshold/NAPs/"),
#         ("napath", "./results_mnistCNN/NAPaths/NAPaths_", "./results_mnistCNN/res/threshold/NAPaths/"),
#         # ("nap_last_layer", "./results_mnistCNN/NAPs/NAPs_", "./results_mnistCNN/res/threshold/NAPs_LastLayer/"),
#     ]

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     nn = NAP.get_NN_ONNX(onnx_file, actFun="relu").to(device)
#     nn.eval()
#     h_size = res.get_h_size(nn)

#     for delta in [0.95]:
#         for monitor_type, monitor_base_dir, threshold_dir in configs:
#             run_binary_evaluation(
#                 monitor_type=monitor_type,
#                 nn=nn,
#                 h_size=h_size,
#                 monitor_dir=f"{monitor_base_dir}{delta}/*",
#                 threshold_dir=threshold_dir,
#                 ind_path=ind_test_path,
#                 ood_path=ood_test_path,
#                 output_csv=output_dir / f"binary_eval_{monitor_type}_delta_{delta}.csv",
#                 p_rates=[0.8],
#                 delta=delta,
#             )

#     print(f"\nCsv Saved: {output_dir}")