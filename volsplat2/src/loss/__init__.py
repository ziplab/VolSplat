from .loss import Loss
from .loss_depth import LossDepth, LossDepthCfgWrapper
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_l1 import LossL1, LossL1CfgWrapper
from .loss_ssim import LossSsim, LossSsimCfgWrapper
from .loss_opacity import LossOpacity, LossOpacityCfgWrapper
from .loss_scale import LossScale, LossScaleCfgWrapper

LOSSES = {
    LossDepthCfgWrapper: LossDepth,
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossL1CfgWrapper: LossL1,
    LossSsimCfgWrapper: LossSsim,
    LossOpacityCfgWrapper: LossOpacity,
    LossScaleCfgWrapper: LossScale,
}

LossCfgWrapper = (
    LossDepthCfgWrapper
    | LossLpipsCfgWrapper
    | LossMseCfgWrapper
    | LossL1CfgWrapper
    | LossSsimCfgWrapper
    | LossOpacityCfgWrapper
    | LossScaleCfgWrapper
)


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
