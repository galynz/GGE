import torch
import typing
import facebookresearch_higher as higher
import os

from MLBaseClass import MLBaseClass
from HyperNetClasses import IdentityNet

import pytorch_tabnet.utils as tabnet_utils
from tab_network import TabNet

from torchmetrics.classification import AUROC
from torchmetrics import AveragePrecision, PrecisionRecallCurve
from torchmetrics.utilities.compute import auc as torch_auc

class Maml(MLBaseClass):
    def __init__(self, config: dict) -> None:
        super().__init__(config=config)

        self.hyper_net_class = IdentityNet

    def load_model(self, resume_epoch: int, eps_dataloader: torch.utils.data.DataLoader,
                   resume_checkpoint_path: str, **kwargs) -> dict:
        """Initialize or load the hyper-net and base-net models

        Args:
            hyper_net_class: point to the hyper-net class of interest: IdentityNet for MAML
            resume_epoch: the index of the file containing the saved model
            eps_dataloader:

        Returns: a dictionray consisting of the following key-value pair:
            hypet_net: the hyper neural network
            f_base_net: the base neural network
            optimizer: the optimizer for the parameter of the hyper-net
        """
        # initialize a dictionary containing the parameters of interst
        model = dict.fromkeys(["hyper_net", "f_base_net", "optimizer"])

        if resume_epoch is None:
            resume_epoch = self.config['resume_epoch']

        base_net = self.init_base_net(eps_dataloader)

        params = torch.nn.utils.parameters_to_vector(parameters=base_net.parameters())
        print('Number of parameters of the base network = {0:,}.\n'.format(params.numel()))

        if self.config['network_architecture'] in ['TabNet']:
            model["hyper_net"] = kwargs["hyper_net_class"](base_net=base_net, keep_orig_params=True)
        else:
            model["hyper_net"] = kwargs["hyper_net_class"](base_net=base_net)

        # move to device
        base_net.to(self.config['device'])
        model["hyper_net"].to(self.config['device'])

        # functional base network
        model["f_base_net"] = self.torch_module_to_functional(torch_net=base_net)

        # Clear BatchNorm1d running statistics (transductive batch stats, standard in MAML)
        for m, m_orig in zip(model["f_base_net"].modules(), base_net.modules()):
            if isinstance(m, torch.nn.BatchNorm1d) or isinstance(m_orig, torch.nn.BatchNorm1d):
                m.num_batches_tracked = None
                m.running_mean = None
                m.running_var = None


        # optimizer
        if self.config['optimizer'] == 'Adam':
            model["optimizer"] = torch.optim.Adam(params=model["hyper_net"].parameters(), lr=self.config['meta_lr'],
                                                   weight_decay=self.config['weight_decay'])
        elif self.config['optimizer'] == 'AdamW':
            model["optimizer"] = torch.optim.AdamW(params=model["hyper_net"].parameters(), lr=self.config['meta_lr'],
                                               weight_decay=self.config['weight_decay'])
        else:
            raise Exception('Unknown optimizer')

        # load model if there is saved file
        checkpoint_path = None
        if resume_epoch > 0:
            # path to the saved file
            checkpoint_path = os.path.join(self.config['logdir'], 'Epoch_{0:d}.pt'.format(resume_epoch))

        elif resume_checkpoint_path is not None:
            # path to the saved file
            checkpoint_path = resume_checkpoint_path

        if checkpoint_path is not None:
            # load file
            saved_checkpoint = torch.load(
                f=checkpoint_path,
                map_location=self.config['device'],
                weights_only=True
            )

            # load state dictionaries (supports both full checkpoints and weights-only files)
            state_dict = (
                saved_checkpoint['hyper_net_state_dict']
                if isinstance(saved_checkpoint, dict) and 'hyper_net_state_dict' in saved_checkpoint
                else saved_checkpoint
            )
            model["hyper_net"].load_state_dict(state_dict=state_dict)
            if isinstance(saved_checkpoint, dict) and 'opt_state_dict' in saved_checkpoint:
                model["optimizer"].load_state_dict(state_dict=saved_checkpoint['opt_state_dict'])

            # update learning rate
            for param_group in model["optimizer"].param_groups:
                if param_group['lr'] != self.config['meta_lr']:
                    param_group['lr'] = self.config['meta_lr']

        return model

    def adaptation(self, x: torch.Tensor, y: torch.Tensor, model: dict, return_grad: bool=False,
                   document_loss: bool=False, x_v: torch.Tensor=None,
                   y_v: torch.Tensor=None) -> higher.patch._MonkeyPatchBase:
        """See MLBaseClass for the description"""
        # convert hyper_net to its functional form
        f_hyper_net = higher.patch.monkeypatch(
            module=model["hyper_net"],
            copy_initial_weights=False,
            track_higher_grads=self.config["train_flag"]
        )

        loss_list = []

        for step in range(self.config['num_inner_updates']):
            is_last_step = (step == self.config['num_inner_updates'] - 1)

            q_params = f_hyper_net.fast_params # parameters of the task-specific hyper_net

            # generate task-specific parameter
            base_net_params = f_hyper_net.forward()

            # predict output logits
            if x.dtype != torch.float32:
                x = x.float()
            logits = model["f_base_net"].forward(x, params=base_net_params)

            if self.config['network_architecture'] in ['TabNet']:
                logits, M_loss = logits
            else:
                M_loss = 0

            # calculate classification loss
            loss = self.config['loss_function'](input=logits, target=y)
            loss = loss - self.config['lambda_sparse'] * M_loss

            if document_loss and x_v is not None and y_v is not None:
                logits = model["f_base_net"].forward(x_v, params=base_net_params)
                if self.config['network_architecture'] in ['TabNet']:
                    logits, M_loss = logits
                else:
                    M_loss = 0

                # calculate classification loss
                loss_v = self.config['loss_function'](input=logits, target=y_v)
                loss_v = loss_v - self.config['lambda_sparse'] * M_loss
                loss_list.append(loss_v.item())

            if self.config.get('inner_weight_decay', 0) > 0:
                # Calculate L2 regularization term
                l2_reg = 0.0
                for param in q_params:
                    # Ensure param is not None before calculating the norm
                    if param is not None:
                        l2_reg += torch.sum(param.pow(2))

                # Add the regularization term to the loss
                # The 0.5 factor is conventional in L2 regularization
                loss += self.config['inner_weight_decay'] * 0.5 * l2_reg

            if self.config['first_order']:
                grads = torch.autograd.grad(
                    outputs=loss,
                    inputs=q_params,
                    retain_graph=is_last_step,
                    allow_unused=True
                )
            else:
                grads = torch.autograd.grad(
                    outputs=loss,
                    inputs=q_params,
                    create_graph=True,
                    allow_unused=True
                )

            # Inner-loop gradient clipping
            max_norm = 1.0
            total_norm = torch.norm(torch.stack([torch.norm(g, 2) for g in grads if g is not None]), 2)
            clip_coef = max_norm / (total_norm + 1e-6)
            if clip_coef < 1:
                clipped_gradients = [g * clip_coef if g is not None else None for g in grads]
            else:
                clipped_gradients = grads

            new_q_params = []
            for param, grad in zip(q_params, clipped_gradients):#grads):
                if torch.isnan(higher.optim._add(tensor=param, a1=-self.config['inner_lr'], a2=grad)).any():
                    print('NaN detected in the gradients.')

                new_q_params.append(higher.optim._add(tensor=param, a1=-self.config['inner_lr'], a2=grad))

            f_hyper_net.update_params(new_q_params)

        if return_grad:
            return f_hyper_net, grads, loss_list

        return f_hyper_net, loss_list

    def prediction(self, x: torch.Tensor, adapted_hyper_net: higher.patch._MonkeyPatchBase, model: dict) -> torch.Tensor:
        """See MLBaseClass for the description"""
        # generate task-specific parameter
        base_net_params = adapted_hyper_net.forward()

        logits = model["f_base_net"].forward(x, params=base_net_params)

        return logits

    def validation_loss(self, x: torch.Tensor, y: torch.Tensor, adapted_hyper_net: higher.patch._MonkeyPatchBase, model: dict) -> torch.Tensor:
        """See MLBaseClass for the description"""
        logits = self.prediction(x=x, adapted_hyper_net=adapted_hyper_net, model=model)
        if self.config['network_architecture'] in ['TabNet']:
            logits, M_loss = logits

        else:
            M_loss = 0

        # calculate classification loss
        loss = self.config['loss_function'](input=logits, target=y)
        loss = loss - self.config['lambda_sparse'] * M_loss

        return loss


    def validation_acc(self, x: torch.Tensor, y: torch.Tensor, adapted_hyper_net: higher.patch._MonkeyPatchBase, model: dict) -> float:
        """See MLBaseClass for the description"""
        logits = self.prediction(x=x, adapted_hyper_net=adapted_hyper_net, model=model)
        if self.config['network_architecture'] in ['TabNet']:
            logits, _ = logits

        # calculate classification accuracy
        accuracy = (logits.argmax(dim=1) == y).float().mean().item()

        return accuracy

    def get_class_probabilities_val(
        self, 
        x: torch.Tensor, 
        adapted_hyper_net: higher.patch._MonkeyPatchBase, 
        model: dict
    ) -> torch.Tensor:
        """
        Returns the calculated probabilities for each class based on the model's logits.
        """
        logits = self.prediction(x=x, adapted_hyper_net=adapted_hyper_net, model=model)
        
        if self.config['network_architecture'] in ['TabNet']:
            logits, _ = logits
    
        # Apply softmax along the class dimension (dim=1)
        probabilities = torch.nn.functional.softmax(logits, dim=1)
    
        return probabilities

    def evaluation(self, x_t: torch.Tensor, y_t: torch.Tensor, x_v: torch.Tensor, y_v: torch.Tensor, model: dict,
                   calc_acc: bool = True, calc_auc: bool = False, return_y_pred: bool = False,
                   return_loss_list: bool = False, return_adapted_net: bool = False,
                  calc_ap: bool = False, calc_auprc: bool = False,
                  return_probs: bool = False) -> typing.Tuple:
        
        """See MLBaseClass for the description"""
        
        adapted_hyper_net, loss_list = self.adaptation(x=x_t, y=y_t, model=model,
                                                       document_loss=self.config['document_loss'],
                                                       x_v=x_v, y_v=y_v)

        with torch.no_grad():
            logits = self.prediction(x=x_v, adapted_hyper_net=adapted_hyper_net, model=model)

            if self.config['network_architecture'] in ['TabNet']:
                logits, M_loss = logits
            else:
                M_loss = 0

            # calculate classification loss
            loss = self.config['loss_function'](input=logits, target=y_v)
            loss = loss - self.config['lambda_sparse'] * M_loss

            # Calculate accuracy
            accuracy = (logits.argmax(dim=1) == y_v).float().mean().item() if calc_acc else 0

            # 1. Calculate AUC
            probabilities = torch.nn.functional.softmax(logits, dim=1)[:, 1]
            auc = 0
            if calc_auc:
                # Ensure the metric is on the same device as the data
                auc_metric = AUROC(task="binary").to(logits.device)  # Assuming binary classification
                auc = auc_metric(probabilities, y_v.int()).item()

            # 2. Average Precision (AP)
            ap_score = 0
            if calc_ap:
                ap_metric = AveragePrecision(task="binary").to(logits.device)
                ap_score = ap_metric(probabilities, y_v.int()).item()
    
            # 3. AUPRC (Trapezoidal Area)
            auprc_score = 0
            if calc_auprc:
                # Get the curve points first
                pr_curve = PrecisionRecallCurve(task="binary").to(logits.device)
                precision, recall, thresholds = pr_curve(probabilities, y_v.int())
                
                # Integrate using the trapezoidal rule (auc function)
                # Note: Recall must be the x-axis for PR curves
                auprc_score = torch_auc(recall, precision).item()

        # --- Consolidate and Return Results ---
        results = [loss.item(), accuracy * 100, auc]

        if return_y_pred:
            results.append(logits.argmax(dim=1).detach().cpu())

        if return_loss_list:
            results.append(loss_list)

        if return_adapted_net:
            results.append(adapted_hyper_net)

        if calc_ap:
            results.append(ap_score)

        if calc_auprc:
            results.append(auprc_score)

        if return_probs:
            results.append(probabilities)

        return tuple(results)


    @staticmethod
    def torch_module_to_functional(torch_net: torch.nn.Module) -> higher.patch._MonkeyPatchBase:
        """Convert a conventional torch module to its "functional" form
        """
        f_net = higher.patch.make_functional(module=torch_net)
        f_net.track_higher_grads = False
        f_net._fast_params = [[]]

        return f_net


    def init_base_net(self, eps_dataloader: torch.utils.data.DataLoader) -> torch.nn.Module:
        if self.config['network_architecture'] == 'TabNet':
            base_net = TabNet(input_dim=self.config['input_dim'],
                              output_dim=self.config['num_ways'],
                              n_d=self.config['n_d'],
                              n_a=self.config['n_a'],
                              n_steps=self.config['n_steps'],
                              gamma=self.config['gamma'],
                              n_shared=self.config['n_layers'],
                              n_independent=self.config['n_layers'],
                              momentum=self.config['momentum'],
                              group_attention_matrix=tabnet_utils.create_group_matrix([],
                                                                                      self.config['input_dim']).to(self.config['device']))
            self.reducing_matrix = tabnet_utils.create_explain_matrix(input_dim=self.config['input_dim'],
                                                                      cat_emb_dim=1,
                                                                      cat_idxs=[],
                                                                      post_embed_dim=base_net.embedder.post_embed_dim)

        else:
            raise NotImplementedError('Network architecture is unknown.')

        # ---------------------------------------------------------------
        # run a dummy task to initialize lazy modules defined in base_net
        # ---------------------------------------------------------------
        for eps_data, _, _ in eps_dataloader:
            if torch.isnan(eps_data[0]).all():
                continue
            # split data into train and validation
            split_data = self.config['train_val_split_function'](eps_data=eps_data, k_shot=self.config['k_shot'])
            # run to initialize lazy modules
            base_net.forward(split_data['x_t'])
            break

        return base_net
