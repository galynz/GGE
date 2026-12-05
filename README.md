# GGE: General-purpose deep meta-learning for classification of human transcriptomes with limited data

This repository contains the official PyTorch implementation for the General Gene Expression (GGE) framework.

GGE is a general-purpose few-shot learning framework for bulk transcriptome datasets. By pairing Model-Agnostic Meta-Learning (MAML) with a TabNet base architecture, GGE learns broadly transferable transcriptional programs from heterogeneous public RNA-seq data, enabling robust classification on new, unseen tasks with only a handful of labeled samples.

## Requirements

The codebase relies on Python 3.9+ and PyTorch. To install the required dependencies, run:
```bash
pip install -r requirements.txt
```

## Input Data Format

### Gene List (`--genes-path`)

`--genes-path` points to an Excel file (`.xlsx`) with a header row, where the first column lists the ordered **Ensembl Gene IDs** (without version suffixes, e.g., `ENSG00000069345`). The 1,000-gene list used by the representative GGE model is provided in this repository as `genes.xlsx`.

- **First column**: The ordered list of Ensembl Gene IDs used as input features (1,000 Ensembl IDs matching `--input-dim`). The row order in `genes.xlsx` defines the exact feature order fed into the model (required when using `gge_pretrained_weights.pt`).
- **Additional columns**: Optional (a single-column file containing only the Ensembl Gene IDs is supported; any extra columns are ignored by the loader).
- **Gene alignment**: Each task's expression matrix is aligned to this gene list; any gene present in `--genes-path` but missing from a task's expression file is filled with `0`.

Example (`genes.xlsx`):

| |
| :--- |
| ENSG00000069345 |
| ENSG00000106397 |
| ENSG00000089597 |
| ... |

### Dataset Directory (`--ds-folder`)

`--ds-folder` must follow a split → study/group → task directory hierarchy:

```text
<ds-folder>/
├── train/                           # Used in --train mode
│   └── <study_or_group_1>/
│       ├── <task_1>/
│       │   ├── <prefix>_supp_filtered_processed.csv
│       │   └── <prefix>_matrix_filtered_processed.csv
│       └── <task_2>/
│           ├── <prefix>_supp_filtered_processed.csv
│           └── <prefix>_matrix_filtered_processed.csv
├── val/                             # Used for validation in --train mode
│   └── <study_or_group_2>/
│       └── <task_3>/
│           ├── <prefix>_supp_filtered_processed.csv
│           └── <prefix>_matrix_filtered_processed.csv
└── test/                            # Evaluated in --test mode (and --test-after-train)
    └── <study_or_group_3>/
        └── <task_4>/
            ├── <prefix>_supp_filtered_processed.csv
            └── <prefix>_matrix_filtered_processed.csv
```

> **Note:** During episode sampling, each `<study_or_group>` folder under a split receives equal sampling weight. In `--test` mode, `main.py` evaluates tasks located under `<ds-folder>/test/`.

Each `<task>` folder contains two CSV files (both read with `pd.read_csv(..., index_col=0)`). The `_filtered_processed.csv` filename suffix simply indicates that each file has been filtered to include only the samples matching that task, with no additional expression preprocessing applied beforehand (the two-step min-max scaling is performed automatically at load time via `--standardize`, which is enabled by default):

1. **Features file (`*_supp_filtered_processed.csv`)**:
   - **Rows**: Ensembl Gene IDs without version suffixes (first column as index), matching the Ensembl IDs in `genes.xlsx`.
   - **Columns**: Sample IDs — containing **only the samples belonging to that task**.
   - **Values**: Numeric gene expression values. Two-step min-max scaling (first per sample across genes, then per gene across samples) is applied automatically at load time (`--standardize`, enabled by default).

   ```csv
   GeneID,Sample_1,Sample_2,Sample_3,Sample_4
   ENSG00000069345,12.4,8.1,15.2,9.7
   ENSG00000106397,0.0,3.5,1.2,4.8
   ```

2. **Labels file (`*_matrix_filtered_processed.csv`)**:
   - **Rows**: Sample IDs (first column as index), matching the column headers of the features file (only samples present in both files are retained).
   - **Columns**: One or more target label columns. Each column is treated as a separate classification task (for a single binary task, provide one label column with two class labels and at least 2 samples per class; for standard 5-shot evaluation with `k_shot=5, v_shot=5`, at least 10 samples per class avoids resampling with replacement).

   ```csv
   SampleID,Label
   Sample_1,Control
   Sample_2,Control
   Sample_3,Treated
   Sample_4,Treated
   ```

## Running the Code

The main entry point for running the GGE framework is `main.py`, which logs runs to Weights & Biases (W&B) using credentials loaded from `.env.local` (when `--env local`) or `env.remote` (when `--env remote`).

To launch a single run using the default GGE hyperparameters:

```bash
python main.py --ds-folder <path_to_datasets> --genes-path <path_to_genes.xlsx>
```

To run as a W&B sweep agent instead, pass `--sweep-id`:

```bash
python main.py --ds-folder <path_to_datasets> --genes-path <path_to_genes.xlsx> --sweep-id <wandb_sweep_id>
```

### Key GGE Hyperparameters
The default arguments in `main.py` match the GGE configuration documented in the manuscript:
- Base Learner: TabNet (`n_d = 16`, `n_a = 16`, `n_layers = 2`, `n_steps = 3`, `gamma = 1.4`, `momentum = 0.05`)
- Inner Loop (Task Adaptation): SGD, `inner_lr = 0.4`, `num_inner_updates = 60`, `inner_weight_decay = 0.1`
- Outer Loop (Meta-Learning): Adam, `meta_lr = 0.1`, `minibatch = 120`, `weight_decay = 0.1`
- Regularization & Preprocessing: Sparsity `lambda_sparse = 1e-5`, two-step min-max scaling (`--standardize`, default `True`), Gaussian noise `noise_std = 5e-4`

## Loading Pretrained Representative Model Weights

Pretrained meta-learned initialization weights for the representative GGE model (`gge_pretrained_weights.pt`, 1,000-gene TabNet architecture) are provided as a clean weights-only PyTorch file (`{"hyper_net_state_dict": ...}`, compatible with `weights_only=True`).

### Option 1: Evaluate via `main.py`

Pass the weights file using `--resume-checkpoint-path` in `--test` mode:

```bash
python main.py --test \
    --ds-folder <path_to_datasets> \
    --genes-path <path_to_genes.xlsx> \
    --resume-checkpoint-path <path_to_weights>/gge_pretrained_weights.pt
```

### Option 2: Load in Python

To load the pretrained meta-initialization directly and adapt it to a new binary few-shot task (support set `x_support, y_support` and query set `x_query`, scaled with the two-step min-max normalization over the 1,000 input genes):

```python
import torch
import pytorch_tabnet.utils as tabnet_utils
from HyperNetClasses import IdentityNet
from Maml import Maml
from tab_network import TabNet

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 1. Initialize the GGE TabNet base architecture (default manuscript hyperparameters)
config = {
    "device": device,
    "network_architecture": "TabNet",
    "first_order": True,
    "train_flag": False,
    "input_dim": 1000,
    "num_ways": 2,
    "n_d": 16,
    "n_a": 16,
    "n_steps": 3,
    "gamma": 1.4,
    "n_layers": 2,
    "momentum": 0.05,
    "num_inner_updates": 60,
    "inner_lr": 0.4,
    "inner_weight_decay": 0.1,
    "lambda_sparse": 1e-5,
    "loss_function": torch.nn.CrossEntropyLoss(),
}

base_net = TabNet(
    input_dim=config["input_dim"],
    output_dim=config["num_ways"],
    n_d=config["n_d"],
    n_a=config["n_a"],
    n_steps=config["n_steps"],
    gamma=config["gamma"],
    n_shared=config["n_layers"],
    n_independent=config["n_layers"],
    momentum=config["momentum"],
    group_attention_matrix=tabnet_utils.create_group_matrix([], config["input_dim"]).to(device),
).to(device)

# 2. Wrap in IdentityNet and load pretrained weights
hyper_net = IdentityNet(base_net=base_net, keep_orig_params=True).to(device)
checkpoint = torch.load("gge_pretrained_weights.pt", map_location=device, weights_only=True)
hyper_net.load_state_dict(checkpoint["hyper_net_state_dict"], strict=True)

# 3. Build functional base network with cleared BatchNorm running stats (standard transductive MAML)
f_base_net = Maml.torch_module_to_functional(base_net)
for m in f_base_net.modules():
    if isinstance(m, torch.nn.BatchNorm1d):
        m.num_batches_tracked = None
        m.running_mean = None
        m.running_var = None

model = {"hyper_net": hyper_net, "f_base_net": f_base_net}
maml = Maml(config=config)

# 4. Adapt on a new task's support set and predict on the query set
# x_support: (2 * k_shot, 1000) float32 tensor, y_support: (2 * k_shot,) long tensor in {0, 1}
# x_query:   (n_query, 1000) float32 tensor
adapted_net, _ = maml.adaptation(x=x_support.to(device), y=y_support.to(device), model=model)
with torch.no_grad():
    probs = maml.get_class_probabilities_val(x=x_query.to(device), adapted_hyper_net=adapted_net, model=model)
    preds = probs.argmax(dim=1)
```

> **Note:** Because these are MAML meta-initialization weights, they are designed to be adapted on a task's support set via `maml.adaptation(...)` before predicting on query samples.

> **Note:** In a few cases, a single GEO series (gse_id) appears in multiple rows with identical labels. This occurs only when a GSE submission contains multiple input files — for example, when experimental conditions are split at the file level (as uploaded in the original GEO entry), or when multiple preprocessing or quantification formats are deposited. In all cases, the split to train/validation/test groups was applied at the dataset level and therefore such pairs of tasks are included in the same split. 


## Credits and Acknowledgements

This codebase builds upon several open-source libraries and repositories:
- MAML implementation adapted from [cnguyen10/few_shot_meta_learning](https://github.com/cnguyen10/few_shot_meta_learning)
- TabNet base architecture from [pytorch-tabnet](https://github.com/dreamquark-ai/tabnet)
- Higher-order gradients using [facebookresearch/higher](https://github.com/facebookresearch/higher) (vendored in this repository to ensure specific compatibility)