# NAP-based Monitoring of Neural Network Classifiers

Official code for the paper:

> **Evaluation of NAP-based approaches for monitoring Neural Network classifiers**
> Islem Touati, Abderraouf Boussif — Univ. Gustave Eiffel, COSYS-ESTAS
> *International Conference on Control, Decision and Information Technologies (CoDIT 2026)*

This repository implements and evaluates three runtime monitors for CNN image classifiers. All of them rely on **Neural Activation Patterns (NAP)**, i.e. the active/inactive states of hidden neurons for a given input.

| Approach | What is monitored |
|----------|-------------------|
| **NAP**    | Active / inactive neurons over all hidden layers |
| **NAPL**   | Active / inactive neurons of the last hidden layer only |
| **NAPath** | Active / inactive neural paths across successive layers |

Each monitor works in two phases:
1. **Offline**: class-wise reference patterns are extracted from the training set, controlled by a threshold **δ** (a neuron/path is kept if it is active, or inactive, in at least δ × |X_c| samples of class c).
2. **Online**: for each test input, the monitor computes the similarity between its pattern and each reference pattern (weighted by **p** between active and inactive parts) and raises an alarm when the most similar class differs from the network's prediction, or when the input is detected as out-of-distribution.

The monitors are evaluated in two settings:

| Setting | Model | In-distribution | Out-of-distribution |
|---------|-------|-----------------|---------------------|
| ID  | CNN (`--arch cnn`) | MNIST    | — |
| ID  | VGG (`--arch vgg`) | CIFAR-10 | — |
| OOD | CNN (`--arch cnn`) | MNIST    | Fashion-MNIST |
| OOD | VGG (`--arch vgg`) | CIFAR-10 | SVHN |

---

## Repository structure

```
nap-monitoring/
├── main.py                    # Entry point: runs ID / OOD experiments
├── requirements.txt
├── CNN/                       # Code for the MNIST CNN
│   ├── nn_builder.py          # Loads the ONNX model
│   ├── read_data.py           # Data loading
│   ├── nap.py                 # NAP and NAPL extraction
│   ├── napath.py              # NAPath extraction
│   ├── monitoring.py          # Online monitoring (similarity, noise, alarms)
│   ├── NAP_testing_functions.py
│   ├── eval_nap_ood.py        # OOD evaluation
│   ├── metrics.py             # TPR, TNR, FPR, FNR, F1, MCC, ...
│   ├── results.py             # Result export
│   ├── helpers.py
│   └── utils.py
├── VGG/                       # Same structure, for the CIFAR-10 VGG model
├── Datasets-Full/
│   ├── IND/
│   │   ├── data_mnist/        # prepare_mnist_data.py + NN_models/ (ONNX)
│   │   └── data_cifar/        # prepare_cifar_data.py + NN_models/ (ONNX)
│   └── OOD/
│       ├── data_mnist/        # prepare_mnist.py
│       ├── data_fashion_mnist/# prepare_fashion_mnist_data.py
│       ├── data_cifar/        # prepare_cifar.py
│       └── data_svhn/         # prepare_svhn_data.py
└── Results/
    ├── IND/                   # Results of the ID experiments
    └── OOD/                   # Results of the OOD experiments
```

The trained classifiers are provided in ONNX format in the `NN_models/` folder of each dataset directory:

| Model | Dataset | Test accuracy |
|-------|---------|---------------|
| CNN: 2 conv blocks (32, 64 filters) + FC (512, 128) | MNIST    | 99.17 % |
| VGG-based CNN (64 → 512 filters)                     | CIFAR-10 | 92.17 % |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Islemds/nap-monitoring.git
cd nap-monitoring
```

### 2. Create a virtual environment

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install the dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Data preparation

Each dataset is prepared by a script located in its own folder. Run each script **from its folder**.

### In-distribution datasets

```bash
# MNIST
cd Datasets-Full/IND/data_mnist
python prepare_mnist_data.py
cd ../../..

# CIFAR-10
cd Datasets-Full/IND/data_cifar
python prepare_cifar_data.py
cd ../../..
```

### Out-of-distribution datasets

```bash
# MNIST (ID reference for the OOD setting)
cd Datasets-Full/OOD/data_mnist
python prepare_mnist.py
cd ../../..

# Fashion-MNIST (OOD for MNIST)
cd Datasets-Full/OOD/data_fashion_mnist
python prepare_fashion_mnist_data.py
cd ../../..

# CIFAR-10 (ID reference for the OOD setting)
cd Datasets-Full/OOD/data_cifar
python prepare_cifar.py
cd ../../..

# SVHN (OOD for CIFAR-10)
cd Datasets-Full/OOD/data_svhn
python prepare_svhn_data.py
cd ../../..
```

---

## Running the experiments

All experiments are launched from the root of the repository with `main.py`.

| Option | Values | Description |
|--------|--------|-------------|
| `--arch`  | `cnn`, `vgg` | Model and dataset: `cnn` = MNIST, `vgg` = CIFAR-10 |
| `--mode`  | `ind` (default), `ood` | In-distribution or out-of-distribution setting |
| `--build` | flag | Builds the reference patterns (offline phase) before running the monitors |

### In-distribution setting (Tables I and II)

```bash
# CNN on MNIST
python main.py --arch cnn --build

# VGG on CIFAR-10
python main.py --arch vgg --build
```

The monitors are evaluated for δ ∈ {0.80, 0.85, 0.90, 0.95, 1.0} and p ∈ {0.0, 0.1, …, 1.0}.

### Out-of-distribution setting (Table III)

```bash
# CNN: MNIST vs Fashion-MNIST
python main.py --arch cnn --mode ood --build

# VGG: CIFAR-10 vs SVHN
python main.py --arch vgg --mode ood --build
```

In the OOD setting, the best (δ, p) configuration from the ID setting is used. An input is accepted as in-distribution if its maximum similarity is above the 5th percentile and its minimum noise is below the 95th percentile of the scores obtained on correctly classified ID test images.

### Outputs

Results are written to:
- `Results/IND/` for the in-distribution experiments (alarms, TNR, TPR, FNR, FPR for each δ and p),
- `Results/OOD/` for the out-of-distribution experiments (confusion matrix, accuracy, precision, recall, F1, specificity, MCC).

---

## Main results

**In-distribution:** all three monitors keep a high TNR (≈ 99.3–99.7 %) and a false-alarm rate below 1 %. Misclassification detection remains limited: TPR up to 46 % on MNIST (best: NAPath) and 4–9 % on CIFAR-10 (most stable: NAPL).

**Out-of-distribution:**

| Setting | Method | Accuracy | Recall | F1 | MCC |
|---------|--------|----------|--------|----|-----|
| MNIST / Fashion-MNIST | NAP    | 0.92 | 0.91 | 0.92 | 0.84 |
|                       | NAPL   | **0.93** | **0.93** | **0.93** | **0.87** |
|                       | NAPath | 0.84 | 0.75 | 0.83 | 0.69 |
| CIFAR-10 / SVHN       | NAP    | 0.70 | 0.64 | 0.75 | 0.44 |
|                       | NAPL   | **0.74** | **0.69** | **0.79** | **0.50** |
|                       | NAPath | **0.74** | 0.67 | 0.76 | **0.50** |

See the paper for the full tables and the discussion.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{touati2026nap,
  title     = {Evaluation of {NAP}-based approaches for monitoring Neural Network classifiers},
  author    = {Touati, Islem and Boussif, Abderraouf},
  booktitle = {2026 International Conference on Control, Decision and Information Technologies (CoDIT)},
  year      = {2026}
}
```

## License

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

This project is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/) (CC BY-NC 4.0).
You are free to use, share and adapt this code for **non-commercial purposes**, provided that you give appropriate credit by citing the paper.
For commercial use, please contact the authors. See [LICENSE](LICENSE) for details.

## Contact

## Contact

- **Islem Touati**: PhD Student, Univ. Gustave Eiffel, COSYS-ESTAS — islem.touati@univ-eiffel.fr
- **Abderraouf Boussif**: Research Associate, Univ. Gustave Eiffel, COSYS-ESTAS — abderraouf.boussif@univ-eiffel.fr

Univ. Gustave Eiffel, COSYS-ESTAS, 20 rue Élisée Reclus, F-59666 Villeneuve d'Ascq, France
