import os
import abc
import pickle
import typing
import numpy as np
import pandas as pd
import torch
import facebookresearch_higher as higher

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from sklearn.metrics import f1_score, precision_score, recall_score, classification_report


# --------------------------------------------------
# Default configuration
# --------------------------------------------------
config = {} # initialize a configuration dictionary

# Hardware
config['device'] = torch.device('cuda:0' if torch.cuda.is_available() \
    else torch.device('cpu'))

# Dataset
config['ds_folder'] = './datasets' # path to the folder containing the dataset

# Meta-learning method
config['ml_algorithm'] = 'MAML'
config['first_order'] = True

# Task-related
config['k_shot'] = 5
config['v_shot'] = 5

# Training related parameters
config['network_architecture'] = 'TabNet' 
config['num_inner_updates'] = 60
config['inner_lr'] = 0.4
config['meta_lr'] = 0.1
config['inner_weight_decay'] = 0.1
config['weight_decay'] = 0.1
config['lambda_sparse'] = 1e-5
config['minibatch'] = 120 # mini-batch of tasks
config['minibatch_print'] = 50
config['num_episodes_per_epoch'] = 1000 
config['num_epochs'] = 1
config['resume_epoch'] = 0
config['n_d'] = 16
config['n_a'] = 16
config['n_steps'] = 3
config['gamma'] = 1.4
config['n_layers'] = 2
config['momentum'] = 0.05
config['standardize'] = True
config['noise_std'] = 5e-4
config['noise_std_test'] = 5e-4

# Testing
config['num_episodes'] = 100
config['num_episodes_val'] = 10

# Log
config['logdir'] = './logs'

# --------------------------------------------------
# Meta-learning class
# --------------------------------------------------
class MLBaseClass(object):
    """Meta-learning class for MAML
    """
    __metaclass__ = abc.ABCMeta

    @abc.abstractmethod
    def __init__(self, config: dict = config) -> None:
        """Initialize an instance of a meta-learning algorithm
        """
        self.config = config
        return
    
    @abc.abstractmethod
    def load_model(self, resume_epoch: int, eps_dataloader: torch.utils.data.DataLoader, **kwargs) -> dict:
        """Load the model for meta-learning algorithm
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def adaptation(self, x: torch.Tensor, y: torch.Tensor, model: dict, return_grad: bool = False,
                   document_loss: bool = False, x_v: torch.Tensor=None,
                   y_v: torch.Tensor=None) -> typing.Union[higher.patch._MonkeyPatchBase, torch.Tensor]:
        """Task adaptation step that produces a task-specific model
        Args:
            x: training data of a task
            y: training labels of that task
            model: a dictionary consisting of
                - "hyper_net", "f_base_net", "optimizer"
            return_grad: return the gradient of the loss w.r.t. the adapted hyper-net's parameters
            document_loss: whether to document the losses of the adaptation step (per task)
            x_v: validation data of a task (optional, used when document_loss is True)
            y_v: validation labels of a task (optional, used when document_loss is True)
        Returns: a task-specific model
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def prediction(self, x: torch.Tensor, adapted_hyper_net: typing.Union[torch.Tensor, higher.patch._MonkeyPatchBase], model: dict) -> typing.Union[torch.Tensor, typing.List[torch.Tensor]]:
        """Calculate logits of data

        Args:
            x: data of a task
            adapted_hyper_net: the adapted hypernet
            model: dictionary consisting of the model and its optimizer

        Returns: prediction logits of data x
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def validation_loss(self, x: torch.Tensor, y: torch.Tensor, adapted_hyper_net: typing.Union[torch.Tensor, higher.patch._MonkeyPatchBase], model: dict) -> torch.Tensor:
        """Calculate the validation loss to update the meta-paramter

        Args:
            x: data in the validation subset
            y: corresponding labels in the validation subset
            adapted_hyper_net: the adapted hypernet
            model: dictionary consisting of the model and its optimizer

        Return: loss on the validation subset
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def validation_acc(self, x: torch.Tensor, y: torch.Tensor, adapted_hyper_net: higher.patch._MonkeyPatchBase,
                       model: dict) -> float:
        """Calculate the accuracy of the validation subset
        Args:
            x: data in the validation subset
            y: corresponding labels in the validation subset
            adapted_hyper_net: either the prototypes of classes or the adapted hypernet
            model: dictionary consisting of the model and its optimizer

        Returns: accuracy of the validation subset
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def evaluation(self, x_t: torch.Tensor, y_t: torch.Tensor, x_v: torch.Tensor, y_v: torch.Tensor, model: dict,
                   calc_acc: bool = True, calc_auc: bool = False, return_y_pred: bool = False,
                   return_loss_list: bool = False) -> typing.Tuple[float, float]:
        """Calculate loss and accuracy of the given task

        Args:
            x_t, y_t, x_v, y_v: the data of task
            model:

        Returns: two scalars: loss and accuracy
        """
        raise NotImplementedError()

    def _process_task(self, x_t, y_t, x_v, y_v, model, log_task_metrics=False, return_adapted_net=False):
        """
        Processes a single meta-learning task: adaptation, loss calculation, and metric collection.
        This function computes and returns the validation loss for backpropagation.
        """
        # 1. Adapt on the support set (x_t, y_t)
        adapted_hyper_net, query_loss_list = self.adaptation(
            x=x_t, y=y_t, model=model, document_loss=log_task_metrics, x_v=x_v, y_v=y_v
        )

        # 2. Calculate the loss on the query set (x_v, y_v) for the meta-update
        # This loss tensor still has its graph for backpropagation.
        loss_v = self.validation_loss(x=x_v, y=y_v, adapted_hyper_net=adapted_hyper_net, model=model)

        # 3. If logging, compute extra metrics (this part is self-contained)
        task_log = {}
        if log_task_metrics:
            with torch.no_grad():
                # Get pre-adaptation accuracy
                # Note: Re-patching here is slightly inefficient but isolates logic.
                f_hyper_net_pre = higher.patch.monkeypatch(model["hyper_net"], copy_initial_weights=False,
                                                           track_higher_grads=False)
                acc_v_pre = self.validation_acc(x=x_v, y=y_v, adapted_hyper_net=f_hyper_net_pre, model=model)
                del f_hyper_net_pre

                # Get post-adaptation metrics
                loss_t = self.validation_loss(x=x_t, y=y_t, adapted_hyper_net=adapted_hyper_net, model=model)
                acc_v = self.validation_acc(x=x_v, y=y_v, adapted_hyper_net=adapted_hyper_net, model=model)
                prob_v = self.get_class_probabilities_val(x=x_v, adapted_hyper_net=adapted_hyper_net, model=model)

                task_log = {
                    "loss": loss_v.item(),
                    "accuracy": acc_v,
                    "accuracy_pre": acc_v_pre,
                    # Move probabilities to CPU and convert to standard Python list
                    "probabilities": prob_v.cpu().tolist(),
                    "true_labels": y_v.cpu().tolist(),
                    # ΔQuery Accuracy: Improvement after adaptation
                    "delta_query_acc": acc_v - acc_v_pre,
                    # Support–Query Gap: Generalization gap from support to query set
                    "support_query_gap": (loss_v - loss_t).item(),
                    # Query Slope: Rate of improvement on query set during adaptation
                    "query_slope": np.polyfit(np.arange(len(query_loss_list)), query_loss_list, 1)[0] if len(
                        query_loss_list) > 1 else None,
                    "query_loss_list": ";".join([str(z) for z in query_loss_list]),
                    "nunique_v_0": len(
                        torch.unique(x_v[:self.config['v_shot']], dim=0)),
                    "nunique_v_1": len(
                        torch.unique(x_v[self.config['v_shot']:], dim=0)),
                    "nunique_t_0": len(
                        torch.unique(x_t[:self.config['k_shot']], dim=0)),
                    "nunique_t_1": len(
                        torch.unique(x_t[self.config['k_shot']:], dim=0))
                }

        # 4. Clean up the large adapted network to free memory
        if return_adapted_net:
            task_log["adapted_net"] = adapted_hyper_net
        else:
            del adapted_hyper_net

        return loss_v, task_log

    def train(self, train_dataloader: torch.utils.data.DataLoader,
              val_dataloader: typing.Optional[torch.utils.data.DataLoader],
              model: dict = None) -> tuple:
        """
        Main training loop for the meta-learning model.
        Args:
            train_dataloader: the generator that generate train episodes/tasks
            val_dataloader: the generator that generate validation episodes/tasks
            model: the model to train

        """
        print(f"Training is started. Log is stored at {self.config['logdir']}.\n")

        if model is None:
            model = self.load_model(resume_epoch=self.config['resume_epoch'],
                                    hyper_net_class=self.hyper_net_class,
                                    eps_dataloader=train_dataloader,
                                    resume_checkpoint_path=self.config['resume_checkpoint_path'])

        tb_writer = SummaryWriter(log_dir=self.config['logdir'])

        # This will store dicts of floats/strings, not tensors
        all_task_logs_train = []
        all_task_logs_val = []  # This would be populated by self.evaluate

        # Save the initial state of the model before training starts
        print("Saving initial model state before training...")
        initial_checkpoint = {
            "hyper_net_state_dict": model["hyper_net"].state_dict(),
            "opt_state_dict": model["optimizer"].state_dict()
        }
        checkpoint_path = os.path.join(self.config['logdir'], 'before_training.pt')
        torch.save(obj=initial_checkpoint, f=checkpoint_path)
        print(f"Initial model state saved to {checkpoint_path}\n")

        # This counter tracks the number of optimization steps (model updates),
        # providing a consistent x-axis for comparing runs in TensorBoard.
        global_step = 0

        try:
            for epoch_id in range(self.config['resume_epoch'], self.config['resume_epoch'] + self.config['num_epochs']):
                model["hyper_net"].train()  # Set model to training mode

                # These variables will track loss for logging purposes.
                loss_minibatch_monitor = 0.
                episodes_since_last_log = 0

                delta_query_acc_monitor = 0.
                support_query_gap_monitor = 0.
                query_slope_monitor = 0.

                # --- INNER LOOP: Iterate over tasks  ---
                model["optimizer"].zero_grad()
                progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch_id}", leave=False)
                total_loss = 0.0 # track the running average of the loss
                for eps_count, (eps_data, eps_folder, eps_orig_labels) in enumerate(progress_bar):

                    if eps_count >= self.config['num_episodes_per_epoch']:
                        break

                    # Prepare data
                    # Split into support (x_t, y_t) and query (x_v, y_v)
                    split_data = self.config['train_val_split_function'](eps_data=eps_data,
                                                                         k_shot=self.config['k_shot'])
                    # Move data to GPU (if there is a GPU)
                    x_t, y_t, x_v, y_v = [d.to(self.config['device']) for d in
                                          (split_data['x_t'], split_data['y_t'], split_data['x_v'], split_data['y_v'])]

                    if torch.count_nonzero(x_t) == 0 or torch.var(x_t) <= self.config['filter_var_threshold']:
                        continue

                    # Process one task and get the loss for backpropagation
                    meta_loss, task_log = self._process_task(x_t, y_t, x_v, y_v, model,
                                                             log_task_metrics=self.config['log_task_train'])

                    # Update the progress bar's display with the running average loss
                    total_loss += meta_loss.item()
                    progress_bar.set_postfix(loss=f'{total_loss / (eps_count + 1):.4f}')

                    if self.config['log_task_train']:
                        task_log["epoch"] = epoch_id
                        task_log["task"] = eps_folder[0]
                        task_log["labels"] = str([eps_orig_labels[0], eps_orig_labels[-1]])#str(sorted(list(set(eps_orig_labels))))
                        task_log["eps_count"] = eps_count + (epoch_id * self.config['num_episodes_per_epoch'])
                        all_task_logs_train.append(task_log)

                    if torch.isnan(meta_loss):
                        raise ValueError("Loss is NaN. Stopping training.")

                    # Normalize loss for gradient accumulation and backpropagate
                    meta_loss_normalized = meta_loss / self.config["minibatch"]
                    # Calculate gradients w.r.t. hyper_net's parameters
                    meta_loss_normalized.backward()

                    loss_minibatch_monitor += meta_loss.item()
                    del meta_loss  # Explicitly free memory

                    # Accumulate custom metrics from the task_log dictionary
                    delta_query_acc_monitor += task_log.get("delta_query_acc", 0.0)
                    support_query_gap_monitor += task_log.get("support_query_gap", 0.0)
                    query_slope_monitor += task_log.get("query_slope", 0.0)

                    episodes_since_last_log += 1


                    # --- META-UPDATE STEP ---
                    if (eps_count + 1) % self.config['minibatch'] == 0:
                        model["optimizer"].step()
                        model["optimizer"].zero_grad()
                        global_step += 1

                        # Log the accumulated training loss
                        if (eps_count + 1) % self.config['minibatch_print'] == 0:
                            # Calculate averages
                            avg_loss = loss_minibatch_monitor / episodes_since_last_log
                            avg_delta_acc = delta_query_acc_monitor / episodes_since_last_log
                            avg_gap = support_query_gap_monitor / episodes_since_last_log
                            avg_slope = query_slope_monitor / episodes_since_last_log
                            # Log to TensorBoard
                            tb_writer.add_scalar(tag="Train/Loss", scalar_value=avg_loss,
                                                 global_step=global_step)
                            tb_writer.add_scalar("Train/Delta_Query_Acc", avg_delta_acc, global_step)
                            tb_writer.add_scalar("Train/Support_Query_Gap", avg_gap, global_step)
                            tb_writer.add_scalar("Train/Query_Slope", avg_slope, global_step)

                            # Reset all monitors for the next interval
                            loss_minibatch_monitor = 0.
                            episodes_since_last_log = 0
                            delta_query_acc_monitor = 0.
                            support_query_gap_monitor = 0.
                            query_slope_monitor = 0.

                if episodes_since_last_log > 0:
                    avg_loss = loss_minibatch_monitor / episodes_since_last_log
                    avg_delta_acc = delta_query_acc_monitor / episodes_since_last_log
                    avg_gap = support_query_gap_monitor / episodes_since_last_log
                    avg_slope = query_slope_monitor / episodes_since_last_log
                    tb_writer.add_scalar(tag="Train/Loss", scalar_value=avg_loss, global_step=global_step)
                    tb_writer.add_scalar("Train/Delta_Query_Acc", avg_delta_acc, global_step)
                    tb_writer.add_scalar("Train/Support_Query_Gap", avg_gap, global_step)
                    tb_writer.add_scalar("Train/Query_Slope", avg_slope, global_step)

                # --- VALIDATION: Run once at the end of each epoch ---
                if val_dataloader is not None:
                    model["hyper_net"].eval()  # Set model to evaluation mode
                    print(f"\nRunning validation for epoch {epoch_id}...")

                    # Assuming self.evaluate is refactored to handle this cleanly
                    val_results = self.evaluate(
                        num_eps=self.config['num_episodes_val'],
                        eps_dataloader=val_dataloader,
                        model=model,
                        epoch_id=epoch_id,
                    )

                    # Unpack results from your evaluate function
                    mean_val_loss = val_results.get("mean_loss", 0)
                    mean_val_acc = val_results.get("mean_accuracy", 0)
                    mean_val_auc = val_results.get("mean_auc", 0)

                    mean_delta_acc = val_results.get("mean_delta_query_acc", 0)
                    mean_gap = val_results.get("mean_support_query_gap", 0)
                    mean_slope = val_results.get("mean_query_slope", 0)

                    tb_writer.add_scalar("Val/Loss", mean_val_loss, epoch_id)
                    tb_writer.add_scalar("Val/Accuracy", mean_val_acc, epoch_id)
                    tb_writer.add_scalar("Val/AUC", mean_val_auc, epoch_id)

                    tb_writer.add_scalar("Val/Loss_median", val_results.get("median_loss", 0), epoch_id)
                    tb_writer.add_scalar("Val/Accuracy_median", val_results.get("median_accuracy", 0), epoch_id)
                    tb_writer.add_scalar("Val/AUC_median", val_results.get("median_auc", 0), epoch_id)

                    tb_writer.add_scalar("Val/Loss_std", val_results.get("std_loss", 0), epoch_id)
                    tb_writer.add_scalar("Val/Accuracy_std", val_results.get("std_accuracy", 0), epoch_id)
                    tb_writer.add_scalar("Val/AUC_std", val_results.get("std_auc", 0), epoch_id)

                    tb_writer.add_scalar("Val/Delta_Query_Acc", mean_delta_acc, epoch_id)
                    tb_writer.add_scalar("Val/Support_Query_Gap", mean_gap, epoch_id)
                    tb_writer.add_scalar("Val/Query_Slope", mean_slope, epoch_id)

                    all_task_logs_val.append(val_results.get("tasks_specific_loss", []))

                    print(f"Epoch {epoch_id} - Val Loss: {mean_val_loss:.4f}, Val Acc: {mean_val_acc:.2f}%")

                # --- Save model checkpoint at the end of the epoch ---
                checkpoint_path = os.path.join(self.config['logdir'], f'Epoch_{epoch_id + 1}.pt')
                torch.save({
                    "hyper_net_state_dict": model["hyper_net"].state_dict(),
                    "opt_state_dict": model["optimizer"].state_dict()
                }, checkpoint_path)

            print('Training is completed.')
        finally:
            print('\nClosing Tensorboard writer.')
            tb_writer.close()

        return (mean_val_loss, mean_val_acc, pd.DataFrame(),
                pd.DataFrame(), pd.DataFrame(all_task_logs_train), pd.DataFrame(all_task_logs_val), model)


    def evaluate(self, num_eps: int, eps_dataloader: torch.utils.data.DataLoader, model: dict,
                 progress: bool = False, save_path: str = None,
                 epoch_id: int = 0) -> dict:
        """
        Calculate loss and accuracy of tasks contained in the list 'eps'.
    
        Args:
            num_eps: number of episodes to test
            eps_dataloader: receive an eps_name and output the data of that task
            model: a dictionary
            progress: whether to show tqdm progress bar
            save_path: if provided, intermediate results are saved here on Ctrl+C
    
        Returns:
            A dict with: loss, accuracy, task-wise metrics, auc, global f1, precision, recall, classification_report
        """
        loss = []
        accuracy = []
        auc = []
        tasks_specific_loss = []
    
        all_preds = []
        all_targets = []
    
        iterable = eps_dataloader
        if progress:
            iterable = tqdm(enumerate(eps_dataloader), total=num_eps)
        else:
            iterable = enumerate(eps_dataloader)
    
        try:
            for eps_id, (eps_data, eps_folder, orig_labels) in iterable:
                if eps_id >= num_eps:
                    break
    
                # Split data into train and validation
                split_data = (
                    self.config['train_val_split_function'](eps_data=eps_data, k_shot=self.config['k_shot'])
                )
    
                x_t = split_data['x_t'].to(self.config['device'])
                y_t = split_data['y_t'].to(self.config['device'])
                x_v = split_data['x_v'].to(self.config['device'])
                y_v = split_data['y_v'].to(self.config['device'])
    
                if torch.count_nonzero(x_t) == 0 or torch.var(x_t) <= self.config['filter_var_threshold']:
                    continue
    
                # Evaluate model
                # This flag controls whether to calculate the advanced metrics
                log_advanced_metrics = self.config.get('document_loss', False)

                task_metrics = {"task": eps_folder[0], "step": eps_id, "labels": sorted(list(set(orig_labels))), "epoch_id": epoch_id}
                acc_v_pre = 0
                adapted_hyper_net = None

                # =================================================================
                # STEP A: Calculate Pre-Adaptation Performance (if needed)
                # =================================================================
                if log_advanced_metrics:
                    with torch.no_grad():
                        f_hyper_net_pre = higher.patch.monkeypatch(
                            module=model["hyper_net"], copy_initial_weights=True, track_higher_grads=False
                        )
                        acc_v_pre = self.validation_acc(x=x_v, y=y_v, adapted_hyper_net=f_hyper_net_pre, model=model)

                # =================================================================
                # STEP B: Call the main evaluation function to get post-adaptation results
                # =================================================================
                return_adapted = log_advanced_metrics or (self.config.get("test_adapted_models_dir") is not None)
                eval_results = self.evaluation(
                    x_t=x_t, y_t=y_t, x_v=x_v, y_v=y_v, model=model,
                    calc_acc=True,
                    calc_auc=True,
                    return_y_pred=True,
                    return_loss_list=log_advanced_metrics,
                    return_adapted_net=return_adapted,  # Request the adapted network
                    calc_ap=log_advanced_metrics,
                    calc_auprc=log_advanced_metrics,
                    return_probs=log_advanced_metrics
                )

                # Unpack the results based on what was requested
                if log_advanced_metrics and return_adapted:
                    loss_tmp, accuracy_tmp, auc_tmp, y_pred, query_loss_list, adapted_hyper_net, ap, auprc, probs = eval_results
                elif log_advanced_metrics:
                    loss_tmp, accuracy_tmp, auc_tmp, y_pred, query_loss_list, ap, auprc, probs = eval_results
                elif return_adapted:
                    loss_tmp, accuracy_tmp, auc_tmp, y_pred, adapted_hyper_net = eval_results
                else:
                    loss_tmp, accuracy_tmp, auc_tmp, y_pred = eval_results
                    query_loss_list = []  # ensure variable exists

                # Aggregate base results
                loss.append(loss_tmp)
                accuracy.append(accuracy_tmp)
                auc.append(auc_tmp)
                all_preds.append(y_pred.detach().cpu())
                all_targets.append(y_v.detach().cpu())

                task_metrics.update({"loss": loss_tmp, "accuracy": accuracy_tmp/100.0, "AUC": auc_tmp,
                                     "nunique_v_0": len(torch.unique(x_v[:self.config['v_shot']], dim=0)),
                                     "nunique_v_1": len(torch.unique(x_v[self.config['v_shot']:], dim=0)),
                                     "nunique_t_0": len(torch.unique(x_t[:self.config['k_shot']], dim=0)),
                                     "nunique_t_1": len(torch.unique(x_t[self.config['k_shot']:], dim=0)),
                                     "var_v_0": torch.var(x_v[:self.config['v_shot']]),
                                     "var_v_1": torch.var(x_v[self.config['v_shot']:]),
                                     "var_t_0": torch.var(x_t[:self.config['k_shot']]),
                                     "var_t_1": torch.var(x_t[self.config['k_shot']:])
                                     
                                     })

                # =================================================================
                # STEP C: Calculate and log the derived metrics (if needed)
                # =================================================================
                if log_advanced_metrics:
                    # Use the returned adapted_hyper_net to get support set loss
                    loss_t = self.validation_loss(x=x_t, y=y_t, adapted_hyper_net=adapted_hyper_net, model=model)

                    # Calculate derived metrics
                    delta_query_acc = (accuracy_tmp/100.0) - acc_v_pre
                    support_query_gap = loss_tmp - loss_t
                    query_slope = np.polyfit(np.arange(len(query_loss_list)), query_loss_list, 1)[0] if len(
                        query_loss_list) > 1 else None

                    # Add new metrics to the dictionary for logging
                    task_metrics.update({
                        "accuracy_pre": acc_v_pre,
                        "delta_query_acc": delta_query_acc,
                        "support_query_gap": support_query_gap,
                        "query_slope": query_slope,
                        "query_loss_list": ";".join([str(z) for z in query_loss_list]),
                        "preds": ";".join([str(z) for z in y_pred.detach().cpu()]),
                        "targets": ";".join([str(z) for z in y_v.detach().cpu()]),
                        "probs": ";".join([str(z) for z in probs.detach().cpu()]),
                        "AveragePrecision": ap,
                        "AUPRC": auprc,
                    })

                tasks_specific_loss.append(task_metrics)

                if self.config["test_adapted_models_dir"] is not None:
                    # Create the directory if it doesn't exist
                    os.makedirs(self.config["test_adapted_models_dir"], exist_ok=True)

                    # Sanitize the task name to use as a filename
                    # 2. Sanitize the task name (e.g., folder path)
                    task_name = eps_folder[0].split("/")[-2]
                    safe_task_name = "".join([c if c.isalnum() else "_" for c in task_name])

                    # 3. Sanitize the labels to include in the filename
                    # Ensure labels are strings, sorted for consistency, and joined
                    sorted_labels = sorted([str(lbl)[:40] for lbl in set(orig_labels)])
                    labels_str = "_vs_".join(sorted_labels)
                    safe_labels_str = "".join([c if c.isalnum() else "_" for c in labels_str])

                    # 4. Combine all parts to create a unique, descriptive filename
                    # Format: {task_name}__{labels}__{unique_id}.pth
                    final_filename = f"{safe_task_name}__{safe_labels_str}__eps_{eps_id}.pth"
                    model_save_path = os.path.join(self.config["test_adapted_models_dir"], final_filename)

                    # 5. Save the state dictionary of the adapted model
                    # Saving the state_dict is more robust than saving the whole model object
                    base_net_params = adapted_hyper_net.forward()
                    torch.save(base_net_params, model_save_path)

                    checkpoint = {
                        "hyper_net_state_dict": model["hyper_net"].state_dict(),
                        "opt_state_dict": model["optimizer"].state_dict()
                    }
                    checkpoint_path = model_save_path.replace(".pth", "_state_dict.pth")
                    torch.save(obj=checkpoint, f=checkpoint_path)


                if adapted_hyper_net is not None:
                    del adapted_hyper_net
    
        except KeyboardInterrupt:
            print("\nEvaluation interrupted by user.")
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                pd.DataFrame(tasks_specific_loss).to_excel(save_path, index=False)
                print(f"Partial results saved to: {save_path}")
            raise  # Re-raise to allow graceful termination if needed
    
        # Global classification metrics
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)
        precision = precision_score(all_targets, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_targets, all_preds, average='weighted', zero_division=0)
        class_report = classification_report(all_targets, all_preds)

        if save_path:
            with open(save_path.replace(".xlsx", "_predictions.pkl"), "wb") as f:
                pickle.dump((all_preds, all_targets), f)

        # Compile results into a dictionary for clear access
        results = {
            "mean_loss": np.mean(loss),
            "median_loss": np.median(loss),
            "std_loss": np.std(loss),
            "len_loss": len(loss),

            "mean_accuracy": np.mean(accuracy),
            "median_accuracy": np.median(accuracy),
            "std_accuracy": np.std(accuracy),

            "mean_auc": np.mean(auc),
            "median_auc": np.median(auc),
            "std_auc": np.std(auc),

            "tasks_specific_loss": tasks_specific_loss,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "class_report": class_report

        }
        return results

            

    def test(self, num_eps: int, eps_dataloader: torch.utils.data.DataLoader,
             model: dict = None, tb_writer=None, global_step=0, tag_prefix="Test") -> None:
        """Evaluate the performance
        """
        print("Evaluation is started.\n")

        if model is None:
            model = self.load_model(resume_epoch=self.config["resume_epoch"],
                                    hyper_net_class=self.hyper_net_class,
                                    eps_dataloader=eps_dataloader,
                                    resume_checkpoint_path=self.config["resume_checkpoint_path"])

        test_results = self.evaluate(
            num_eps=num_eps,
            eps_dataloader=eps_dataloader,
            model=model,
            progress=True, save_path=os.path.join(self.config['logdir'], 'tmp_results.xlsx')
        )

        # Unpack results from your evaluate function
        mean_loss = test_results.get("mean_loss", 0)
        std_loss = test_results.get("std_loss", 0)
        len_loss = test_results.get("len_loss", 0)
        mean_acc = test_results.get("mean_accuracy", 0)
        std_acc = test_results.get("std_accuracy", 0)
        mean_auc = test_results.get("mean_auc", 0)
        std_auc = test_results.get("std_auc", 0)

        f1 = test_results.get("f1", 0)
        precision = test_results.get("precision", 0)
        recall = test_results.get("recall", 0)
        class_report = test_results.get("class_report", 0)

        tasks_specific_loss = test_results.get("tasks_specific_loss", 0)

        # --- Console Printing (remains the same) ---
        ci_loss = 1.96 * std_loss / np.sqrt(len_loss)
        ci_acc = 1.96 * std_acc / np.sqrt(len_loss)
        ci_auc = 1.96 * std_auc / np.sqrt(len_loss)

        print(f'NLL = {mean_loss:.4f} +/- {ci_loss:.4f}')
        print(f"Accuracy = {mean_acc:.2f} +/- {ci_acc:.2f}\n")
        print(f"AUC = {mean_auc:.2f} +/- {ci_auc:.2f}\n")
        print(f'F1 Score (weighted): {f1:.4f}')
        print(f'Precision (weighted): {precision:.4f}')
        print(f'Recall (weighted): {recall:.4f}')
        print('\nClassification Report:\n', class_report)

        # --- TensorBoard Logging ---
        if tb_writer is not None:
            print("\nLogging results to TensorBoard...")
            # Log main scalar metrics
            tb_writer.add_scalar(f'{tag_prefix}/Mean_NLL', mean_loss, global_step)
            tb_writer.add_scalar(f'{tag_prefix}/Mean_Accuracy', mean_acc, global_step)
            tb_writer.add_scalar(f'{tag_prefix}/Mean_AUC', mean_auc, global_step)
            tb_writer.add_scalar(f'{tag_prefix}/F1_Score_weighted', f1, global_step)
            tb_writer.add_scalar(f'{tag_prefix}/Precision_weighted', precision, global_step)
            tb_writer.add_scalar(f'{tag_prefix}/Recall_weighted', recall, global_step)

            # Log text-based results for detailed view
            tb_writer.add_text(f'{tag_prefix}/NLL_with_CI', f'{mean_loss:.4f} +/- {ci_loss:.4f}', global_step)
            tb_writer.add_text(f'{tag_prefix}/Accuracy_with_CI', f'{mean_acc:.2f} +/- {ci_acc:.2f}', global_step)
            tb_writer.add_text(f'{tag_prefix}/AUC_with_CI', f'{mean_auc:.2f} +/- {ci_auc:.2f}', global_step)

            # Use <pre> tag for monospaced font and preserving whitespace
            report_text = f"<pre>{class_report}</pre>"
            tb_writer.add_text(f'{tag_prefix}/Classification_Report', report_text, global_step)
            print("Logging complete.")


        return mean_loss, mean_acc, tasks_specific_loss

    def _save_checkpoint(self, model: dict, epoch_id: int, config: dict):
        """Saves the model and optimizer state to a checkpoint file."""
        checkpoint_path = os.path.join(config['logdir'], f'Epoch_{epoch_id + 1}.pt')
        torch.save({
            "hyper_net_state_dict": model["hyper_net"].state_dict(),
            "opt_state_dict": model["optimizer"].state_dict()
        }, checkpoint_path)
        print(f'State dictionaries saved to {checkpoint_path}\n')

    def update_loss_function(self, loss_function):
        self.config['loss_function'] = loss_function
