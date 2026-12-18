from .pde import laplace, line_1d, cylinder_1d, sphere_1d
from .bc import (
    BoundaryCondition,
    DirichletBC,
    NeumannBC,
    RobinBC,
    AdiabaticBC,
    RadiationBC,
    STEFAN_BOLTZMANN,
    InterfaceBC,
    InterfaceRobinBC,
)
from .scaling import ScaleInfo, infer_scales
from .losses import (
    mse,
    charbonnier,
    huber,
    log_cosh,
    linf,
    Loss,
    StandardLoss,
    CAMLGateLoss,
    DeepRitzLoss,
)

from .exact import (
    line_1d_dirichlet_exact,
    line_1d_neumann_exact,
    line_1d_robin_exact,
    cylinder_1d_dirichlet_exact,
    cylinder_1d_neumann_exact,
    cylinder_1d_robin_exact,
    sphere_1d_dirichlet_exact,
    sphere_1d_neumann_exact,
    sphere_1d_robin_exact,
    multilayer_line_exact,
    multilayer_cylinder_exact,
    multilayer_sphere_exact,
)
