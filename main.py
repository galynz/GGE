import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import argparse
import glob
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wandb
from dotenv import load_dotenv
from tqdm import tqdm

from _utils import AddNoiseMinMax
from Maml import Maml
from EpisodeSampler import EpisodeSampler
from datasets.geo_utils import (
    load_geo_datasets_folder,
    get_genes,
    train_val_split_geo,
)
from torch.utils.tensorboard import SummaryWriter

torch.set_default_dtype(torch.float32)

# --- Configuration Setup ---
def setup_arguments():
    """
    Sets up and parses command-line arguments for the script.
    """
    parser = argparse.ArgumentParser(description='Configure Few-Shot Learning Experiment')

    # Dataset arguments
    parser.add_argument('--ds-folder', type=str, default='../datasets',
                        help='Parent folder containing the dataset.')
    parser.add_argument('--genes-path', type=str,
                        help='Path to the Excel file specifying genes to use.')
    parser.add_argument('--grouping-df-path', type=str, default=None,
                        help='Path to a grouping DataFrame for dataset organization, use ";" to separate multiple files.')
    parser.add_argument("--filter-var-threshold", type=float, default=0.005,
                        help="Filter out tasks with variance lower than this threshold.")

    # Model and training arguments
    parser.add_argument('--ml-algorithm', type=str, default='MAML',
                        choices=['MAML'],
                        help='Few-shot learning method to use (MAML).')
    parser.add_argument('--network-architecture', type=str, default='TabNet',
                        choices=['TabNet'],
                        help='The base model architecture (TabNet).')
    parser.add_argument('--first-order', action='store_true', default=True,
                        help='Use first-order approximation for meta-gradient (default: True).')
    parser.add_argument('--no-first-order', dest='first_order', action='store_false',
                        help='Disable first-order approximation.')

    parser.add_argument('--num-ways', type=int, default=2,
                        help='Number of classes per task.')
    parser.add_argument('--k-shot', type=int, default=5,
                        help='Number of training examples per class (support set).')
    parser.add_argument('--v-shot', type=int, default=5,
                        help='Number of validation examples per class (query set).')

    parser.add_argument("--weight-decay", type=float, default=0.1, help="Weight decay for optimizer (outer loop).")
    parser.add_argument("--inner-weight-decay", type=float, default=0.1, help="Weight decay for the inner loop.")

    # Training loop arguments
    parser.add_argument('--num-episodes-per-epoch', type=int, default=1080,
                        help='Number of episodes after which to save meta-parameters during training.')
    parser.add_argument('--num-epochs', type=int, default=1, help='Total number of training epochs.')
    parser.add_argument('--resume-epoch', type=int, default=0, help='Epoch to resume training from.')
    parser.add_argument('--resume-checkpoint-path', type=str, default=None,
                        help='Path to a checkpoint file to resume training.')
    parser.add_argument('--num-workers', type=int, default=1,
                        help='Number of worker processes for data loading.')
    parser.add_argument('--num-episodes', type=int, default=100,
                        help='Number of episodes to use during testing.')
    parser.add_argument('--num-episodes-val', type=int, default=10,
                        help='Number of episodes to use during validation.')
    parser.add_argument('--num-print', type=int, default=1000,
                        help='Print logs every N episodes.')
    parser.add_argument('--optimizer', type=str, default='Adam', help='Optimizer to use (Adam or AdamW).')

    # Feature engineering / data processing arguments
    parser.add_argument('--use_all_genes', action='store_true', default=True,
                        help='Use all available genes instead of a filtered list.')
    parser.add_argument("--noise_std", type=float, default=5e-4,
                        help="Standard deviation of Gaussian noise to add to input data.")
    parser.add_argument("--noise_std_test", default=5e-4, type=float,
                        help="Standard deviation of Gaussian noise to add to input data during testing.")
    parser.add_argument("--standardize", action='store_true', default=True,
                        help='Standardize input data.')
    parser.add_argument('--attempt-merging', action='store_true', default=False,
                        help='Attempt to merge groups if groups are too small.')
    parser.add_argument('--permutation', action='store_true', default=False,
                        help='Permutate input data before training.')

    # W&B arguments
    parser.add_argument('--logdir', type=str, default='./logs',
                        help='Base folder to store model checkpoints and logs. A unique subfolder will be created for each run.')
    parser.add_argument('--sweep-id', type=str,
                        help='Weights & Biases sweep ID to fetch hyperparameters from.')
    parser.add_argument('--env', type=str, default='local', choices=['local', 'remote'],
                        help='Environment type: "local" for local development, "remote" for remote server.')
    parser.add_argument('--log-task-train', action='store_true', default=False,
                        help='Log task-specific training loss.')
    parser.add_argument('--no-log-task-train', dest='log_task_train', action='store_false',
                        help='Do not log task-specific training loss.')
    parser.add_argument('--log-task-val', action='store_true', default=False,
                        help='Log task-specific validation loss.')
    parser.add_argument('--no-log-task-val', dest='log_task_val', action='store_false',
                        help='Do not log task-specific validation loss.')
    parser.add_argument("--test-after-train", action='store_true', default=False,
                        help='Run tests on separate datasets after training completes.')
    parser.add_argument('--document-loss', action='store_true', default=False,
                        help='Document loss on query set during training.')
    parser.add_argument('--test-adapted-models-dir', dest='test_adapted_models_dir', default=None,
                        type=str, help='Directory to save adapted models (only test).')

    # Data sampling arguments
    parser.add_argument("--fill-v", action='store_true', default=True,
                        help='Fill validation set with available samples if insufficient.')
    parser.add_argument("--fill-k", dest='fill_v', action='store_false',
                        help='Do not fill validation set.')
    parser.add_argument("--replacement", action='store_true', default=True,
                        help='Sample episodes with replacement.')
    parser.add_argument("--no-replacement", dest='replacement', action='store_false',
                        help='Sample episodes without replacement.')

    # TabNet and MAML hyperparameter arguments (GGE defaults from manuscript)
    parser.add_argument('--input-dim', type=int, default=1000,
                        help='Input dimension for TabNet model.')
    parser.add_argument('--lambda-sparse', type=float, default=1e-5,
                        help='Lambda sparsity regularization for TabNet.')
    parser.add_argument('--inner-lr', type=float, default=0.4,
                        help='Inner-loop adaptation learning rate.')
    parser.add_argument('--meta-lr', type=float, default=0.1,
                        help='Outer-loop meta-learning rate.')
    parser.add_argument('--minibatch', type=int, default=120,
                        help='Number of tasks per meta-update mini-batch.')
    parser.add_argument('--num-inner-updates', type=int, default=60,
                        help='Number of inner-loop gradient steps for task adaptation.')
    parser.add_argument('--n-d', type=int, default=16,
                        help='TabNet decision-block width.')
    parser.add_argument('--n-a', type=int, default=16,
                        help='TabNet attention-block width.')
    parser.add_argument('--n-steps', type=int, default=3,
                        help='Number of sequential decision steps in TabNet.')
    parser.add_argument('--gamma', type=float, default=1.4,
                        help='TabNet feature-selection relaxation coefficient.')
    parser.add_argument('--n-layers', type=int, default=2,
                        help='Number of GLU layers per shared/independent block in TabNet.')
    parser.add_argument('--momentum', type=float, default=0.05,
                        help='BatchNorm momentum for TabNet.')

    # Mode arguments
    parser.add_argument('--train', dest='train_flag', action='store_true',
                        help='Set the script to training mode.')
    parser.add_argument('--test', dest='train_flag', action='store_false',
                        help='Set the script to testing/evaluation mode.')
    parser.set_defaults(train_flag=True)

    parser.add_argument("--seed", dest='seed', default=None, type=int, help='Random seed for debugging')

    args = parser.parse_args()
    return vars(args)  # Return as a dictionary for easier access


def set_random_seeds(seed):
    """Sets random seeds for reproducibility across PyTorch, NumPy, and Python's random module."""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


class TransformCompose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(dataset, config, dataset_weights=None, is_train=True):
    """
    Creates a PyTorch DataLoader with an EpisodeSampler.
    Handles seeding for reproducibility.
    """
    if config['seed'] is not None:
        generator = torch.Generator()
        generator.manual_seed(config['seed'])
        worker_init_fn = seed_worker
    else:
        generator = None
        worker_init_fn = None

    sampler = torch.utils.data.RandomSampler(data_source=dataset)
    batch_sampler = EpisodeSampler(
        sampler=sampler,
        num_ways=config['num_ways'],
        drop_last=True,
        num_samples_per_class_k=config['k_shot'],
        num_samples_per_class_v=config['v_shot'],
        replacement=config['replacement'],
        fill_v=config['fill_v'],
        dataset_weights=dataset_weights,
        generator=generator,
        random_seed=config['seed'] if config['seed'] is not None else None,
        is_test=not is_train
    )

    return torch.utils.data.DataLoader(
        dataset=dataset,
        batch_sampler=batch_sampler,
        num_workers=config['num_workers'],
        worker_init_fn=worker_init_fn,
        generator=generator,
        pin_memory=True
    )


def load_and_prepare_datasets(config, transformations, dataset_type, genes, dataset_folder, old_format=False):
    """
    Loads and prepares a concatenated dataset for training, validation, or testing.
    Handles error logging for individual dataset loading failures.
    """
    datasets = []
    source_indices = []
    # dataset_folder = os.path.join(config['ds_folder'], dataset_type)

    for i, path in tqdm(enumerate(glob.glob(os.path.join(dataset_folder, "*"))),
                                  desc=f"Loading {dataset_type} datasets"):
        try:
            cur_dataset = load_geo_datasets_folder(
                path,
                genes,
                transform=transformations,
                use_all_genes=config['use_all_genes'],
                grouping_df=config['grouping_df'],
                standardize=config['standardize'],
                old_format=old_format,
                attempt_merging= config['attempt_merging'] if 'attempt_merging' in config else False,
                permutation=config['permutation'] if 'permutation' in config else False,
            )
            datasets.extend(cur_dataset)
            if len(cur_dataset) > 0:
                source_indices.extend([i] * len(cur_dataset))
        except Exception as e:
            continue

    # Count how many datasets came from each source folder
    source_counts = np.bincount(source_indices)
    # The weight for a dataset is 1 divided by the number of datasets from its source folder
    # This ensures the sum of weights for each folder is 1
    task_weights_per_folder = 1.0 / source_counts[source_indices]
    # Normalize these weights so they sum to 1 over the entire collection
    # This gives each FOLDER an equal chance of being picked
    total_folders = len(source_counts)
    datasets_weights = list(task_weights_per_folder / total_folders)

    return torch.utils.data.ConcatDataset(datasets=datasets), datasets_weights


def initialize_meta_learner(config, ml_algorithms_map):
    """Initializes the meta-learning algorithm based on the configuration."""
    ml_algorithm_name = config['ml_algorithm'].capitalize()
    if ml_algorithm_name not in ml_algorithms_map:
        raise ValueError(f"Unknown meta-learning algorithm: {ml_algorithm_name}")

    return ml_algorithms_map[ml_algorithm_name](config=config)


def update_config_from_wandb_sweep(exp_config, wandb_config):
    """Updates the experiment configuration with values from the W&B sweep config."""
    for key in ["inner_lr", "meta_lr", "minibatch", "num_inner_updates",
                "lambda_sparse", "n_d", "n_a", "n_steps", "gamma", "momentum", "n_layers",
                "noise_std", "filter_var_threshold", "weight_decay", "num_episodes", "num_episodes_per_epoch",
                "optimizer", "inner_weight_decay", "num_episodes_val", "noise_std_test", "network_architecture"]:
        if wandb_config.get(key) is not None:
            exp_config[key] = wandb_config[key]

    if "shot" in wandb_config:
        exp_config["k_shot"] = wandb_config["shot"]
        exp_config["v_shot"] = wandb_config["shot"]

    exp_config['minibatch_print'] = np.lcm(exp_config['minibatch'], exp_config['num_print'])


def run_experiment(config):
    """
    Main function to run the meta-learning experiment, including W&B initialization,
    training, and testing.
    """
    pid = os.getpid()
    with wandb.init(project="fewshot-geo", config={**config, "pid": pid}) as run:
        print(f"Started W&B run with PID: {pid}")
        print(f"ML algorithm = {config['ml_algorithm']}")

        wandb_config = wandb.config
        exp_config = config.copy()  # Create a copy to modify with sweep parameters
        update_config_from_wandb_sweep(exp_config, wandb_config)

        # Configure logging directory uniquely for each W&B run
        exp_config['logdir'] = os.path.join(exp_config['logdir'], 'meta_learning',
                                            exp_config['ml_algorithm'].lower(),
                                            exp_config['network_architecture'],
                                            run.id)  # Use wandb.run.id for uniqueness
        Path(exp_config['logdir']).mkdir(parents=True, exist_ok=True)
        print(f"Logging directory for this run: {exp_config['logdir']}")

        # Define data transformations
        transformations = TransformCompose([
            AddNoiseMinMax(noise_std=exp_config['noise_std']),
            torch.from_numpy
        ])

        transformations_test = TransformCompose([
            AddNoiseMinMax(noise_std=exp_config['noise_std_test']),
            torch.from_numpy
        ])

        # Load grouping DataFrame if specified
        # Accept comma-separated paths for grouping_df_path
        if exp_config['grouping_df_path'] is not None:
            paths = exp_config['grouping_df_path'].split(";")
            exp_config['grouping_df'] = [
                pd.read_excel(path.strip(), index_col=0) for path in paths
            ]
        else:
            exp_config['grouping_df'] = None

        # Get gene list
        genes = get_genes(exp_config['genes_path'])

        # Prepare datasets and dataloaders (if in training mode)
        train_dataloader = None
        val_dataloader = None
        test_dataloaders = {}

        if exp_config['train_flag']:
            print("Preparing training and validation datasets...")
            train_dataset, train_dataset_weights = load_and_prepare_datasets(exp_config, transformations, 'train',
                                                                             genes,
                                                                             dataset_folder=os.path.join(exp_config['ds_folder'], 'train'))
            val_dataset, val_dataset_weights = load_and_prepare_datasets(exp_config, transformations, 'val', genes,
                                                                           dataset_folder=os.path.join(exp_config['ds_folder'], 'val'))

            train_dataloader = create_dataloader(train_dataset, exp_config, train_dataset_weights, is_train=True)
            val_dataloader = create_dataloader(val_dataset, exp_config, val_dataset_weights, is_train=True)

            # Prepare test dataloaders for post-train evaluation
            print("Preparing test datasets...")
            for test_folder_name, old_format, con_folder in zip(['test'],
                                                    [False],
                                                    [exp_config['ds_folder']]):
                test_dataset, test_dataset_weights = load_and_prepare_datasets(exp_config, transformations_test,
                                                                               test_folder_name, genes,
                                                                               dataset_folder=os.path.join(con_folder, test_folder_name),
                                                                               old_format=old_format)
                test_dataloaders[test_folder_name] = create_dataloader(test_dataset, exp_config, test_dataset_weights,
                                                                       is_train=False)
            test_dataloaders["train"] = create_dataloader(train_dataset, exp_config, train_dataset_weights,
                                                          is_train=False,)
            test_dataloaders["val"] = create_dataloader(val_dataset, exp_config, val_dataset_weights, is_train=False)
        else:
            print("Preparing test dataset for evaluation...")
            test_dataset, test_dataset_weights = load_and_prepare_datasets(
                exp_config,
                transformations_test,
                'test',
                genes,
                dataset_folder=os.path.join(exp_config['ds_folder'], 'test'),
            )
            test_dataloader = create_dataloader(test_dataset, exp_config, test_dataset_weights, is_train=False)

        # Set loss function and split function
        exp_config['loss_function'] = torch.nn.CrossEntropyLoss()
        exp_config['train_val_split_function'] = train_val_split_geo

        # Initialize meta-learning algorithm based on sweep configuration
        ml_algorithms = {
            'Maml': Maml
        }
        ml_instance = initialize_meta_learner(exp_config, ml_algorithms)

        if exp_config['train_flag']:
            print("Starting meta-training...")
            loss, acc, hyper_net_fi, base_net_fi, task_train_loss, task_val_loss, model = ml_instance.train(
                train_dataloader=train_dataloader,
                val_dataloader=val_dataloader,
            )
            task_val_loss = pd.concat(
                [pd.DataFrame(list(task_val_loss[i].values)) for i in range(len(task_val_loss))])
        else:
            print("Starting meta-testing...")
            tb_writer = SummaryWriter(log_dir=exp_config['logdir'])
            num_total_tasks = len(test_dataloader.dataset)
            loss, acc, tasks_specific_loss = ml_instance.test(
                num_eps=num_total_tasks if exp_config['num_episodes'] == -1 else exp_config['num_episodes'],
                eps_dataloader=test_dataloader,
                tb_writer=tb_writer,
                tag_prefix="Test",
                global_step=0
            )
            task_test_loss = pd.DataFrame(tasks_specific_loss)


        # Log task-specific losses as W&B tables
        if exp_config['train_flag']:  # Only log these if in training mode, as they are results of training
            task_specific_loss_table_train = wandb.Table(
                dataframe=task_train_loss.reset_index().assign(wandb_run=wandb.run.id, wandb_run_name=wandb.run.name)
            )
            wandb.log({"task_specific_loss_train_table": task_specific_loss_table_train})

            task_specific_loss_table_val = wandb.Table(
                dataframe=task_val_loss.reset_index().assign(wandb_run=wandb.run.id, wandb_run_name=wandb.run.name)
            )
            wandb.log({"task_specific_loss_val_table": task_specific_loss_table_val})
        else:
            task_specific_loss_table_test = wandb.Table(
                dataframe=task_test_loss.reset_index().assign(wandb_run=wandb.run.id, wandb_run_name=wandb.run.name)
            )
            wandb.log({"task_specific_loss_test_table": task_specific_loss_table_test})

        # Run tests on separate datasets if enabled
        if exp_config['train_flag'] and exp_config['test_after_train']:
            tb_writer = SummaryWriter(log_dir=exp_config['logdir'])
            for test_name, test_dataloader in test_dataloaders.items():
                print(f"Running tests on {test_name} dataset...")
                num_total_tasks = len(test_dataloader.dataset)
                loss, acc, tasks_specific_loss = ml_instance.test(
                    num_eps=num_total_tasks if exp_config['num_episodes'] == -1 else exp_config['num_episodes'],  # Limiting episodes for post-train test for brevity
                    eps_dataloader=test_dataloader,
                    model=model,
                    tb_writer=tb_writer,
                    tag_prefix=f"Test/{test_name}",
                    global_step=0
                )

                task_specific_loss_table_test = wandb.Table(
                    dataframe=pd.concat([pd.DataFrame(tmp) for tmp in tasks_specific_loss]).reset_index().assign(wandb_run=wandb.run.id, wandb_run_name=wandb.run.name)
                )
                wandb.log({f"task_specific_loss_test_{test_name}_table": task_specific_loss_table_test})


# --- Main Execution ---
if __name__ == "__main__":
    # 1. Load environment variables and parse arguments
    config = setup_arguments()
    load_dotenv(".env.local" if config['env'] == 'local' else "env.remote")

    # 2. Initialize Weights & Biases (login and patch tensorboard once)
    wandb.login(key=os.getenv("WANDB_API_KEY"))
    wandb.tensorboard.patch()

    # 3. Set random seeds for reproducibility (moved here as it's global for the process)
    # Check if 'seed' is not defined or is None
    if config.get('seed') is None:
        # Generate a random 32-bit integer seed
        config['seed'] = random.randint(0, 2**32 - 1)
        print(f"No seed provided. Using randomly generated seed: {config['seed']}")
    
    set_random_seeds(config['seed'])

    # 4. Determine device (moved here as it's global for the process)
    config['device'] = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

    # 5. Start the W&B sweep agent if --sweep-id is provided, otherwise run a single experiment.
    if config.get("sweep_id"):
        wandb.agent(config["sweep_id"], lambda: run_experiment(config), count=50)
    else:
        run_experiment(config)