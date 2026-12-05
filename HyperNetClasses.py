import torch
import typing

from _utils import initialize_parameters

class IdentityNet(torch.nn.Module):
    """Identity hyper-net class for MAML"""
    def __init__(self, base_net: torch.nn.Module, keep_orig_params: typing.Optional[bool] = False, **kwargs) -> None:
        super(IdentityNet, self).__init__()

        # Retrieve and initialize parameters from base_net
        params = [p.clone() for p in base_net.parameters()]
        initialized_params = initialize_parameters(params, keep_orig=keep_orig_params)
        self.params = torch.nn.ParameterList([torch.nn.Parameter(p) for p in initialized_params])

        self.identity = torch.nn.Identity()

    def forward(self) -> typing.List[torch.Tensor]:
        out = []
        for param in self.params:
            temp = self.identity(param)
            out.append(temp)
        return out

