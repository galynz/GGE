import torch
import typing
import numpy as np

def normalize_labels(labels: torch.Tensor) -> typing.Tuple[torch.Tensor, int]:
    """Normalize a list of labels, for example:
    [11, 11, 20, 20, 60, 60, 6, 6] => [0, 0, 1, 1, 2, 2, 3, 3]
    """
    if labels.ndim > 1:
        raise ValueError("Input must be a 1d tensor, not {}".format(labels.ndim))

    out = torch.empty_like(input=labels, device=labels.device)
    
    label_dict = {}
    for i in range(labels.numel()):
        val = labels[i].item()
        
        if val not in label_dict:
            label_dict[val] = torch.tensor(data=len(label_dict), device=labels.device)
        
        out[i] = label_dict[val]
    
    return out, len(label_dict)


def initialize_parameters(params: typing.List[torch.Tensor],
                         keep_orig: typing.Optional[bool] = False,
                         add_to_orig: typing.Optional[bool] = False) -> typing.List[torch.Tensor]:
    """
    Initialize the parameters in the given list.
    """
    initialized_params = []
    if keep_orig and not add_to_orig:
        return params
    for param in params:
        if keep_orig and add_to_orig:
            if param.ndim > 1:
                param = param + torch.nn.init.kaiming_normal_(param, nonlinearity='relu')
            else:
                param = param + torch.rand_like(param)
        elif param.ndim > 1:
            torch.nn.init.kaiming_normal_(param, nonlinearity='relu')
        else:
            torch.nn.init.zeros_(param)
        initialized_params.append(param)
    return initialized_params


class AddNoiseMinMax:
    def __init__(self, noise_std=0):
        self.noise_std = noise_std if noise_std is not None else 0

    def __call__(self, x):
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, size=x.shape)
            x_noisy = x + noise
            return np.clip(x_noisy, 0, 1)
        return x