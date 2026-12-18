from .nn import (
    MLP,
    FCNet,
    ModifiedMLP,
    PirateBlock,
    PirateNet,
    AdaptiveActivation,
    RWFLinear,
    apply_rwf,
    FourierFeatures,
    CuspFeatures,
    ScaledNet,
    HardBCWrapper,
)
from .pinn import PINN, MPINN, SharedTrunkMPINN, AdaIPINN
from .parametric import ParametricWrapper, parametric
from .rfm import MultiDomainRFM
from .caml import CAMLWrapper, solve_caml_offsets