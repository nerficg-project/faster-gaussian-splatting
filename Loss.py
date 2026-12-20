"""FasterGS4D/Loss.py"""

import torch
import torchmetrics

from Framework import ConfigParameterList
from Optim.Losses.Base import BaseLoss
from Methods.FasterGS4D.Model import FasterGS4DModel
from CudaUtils.GaussianSplattingLoss import gaussian_splatting_loss


class FasterGS4DLoss(BaseLoss):
    def __init__(self, loss_config: ConfigParameterList, model: FasterGS4DModel) -> None:
        super().__init__()
        self.add_loss_metric('L1_Color', lambda l1: l1, loss_config.LAMBDA_L1)
        self.add_loss_metric('DSSIM_Color', lambda dssim: dssim, loss_config.LAMBDA_DSSIM)
        if model.ppisp is None:
            self.add_loss_metric('PPISP_REGULARIZATION', lambda: 0.0, 0.0)
        else:
            self.add_loss_metric('PPISP_REGULARIZATION', model.ppisp.model.get_regularization_loss, 1.0)
        self.add_quality_metric('PSNR', torchmetrics.functional.image.peak_signal_noise_ratio)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1, dssim = gaussian_splatting_loss(input, target)
        return super().forward({
            'L1_Color': {'l1': l1},
            'DSSIM_Color': {'dssim': dssim},
            'PPISP_REGULARIZATION': {},
            'PSNR': {'preds': input, 'target': target, 'data_range': 1.0}
        })
