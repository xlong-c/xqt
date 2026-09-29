"""Graph-level quantization transforms (C6)."""

from .base import (
    GraphQuantTransform,
    TransformPlan,
    TransformReport,
    apply_graph_transforms,
)
from .engine import (
    RewriteTransactionReport,
    SpeculativeRewriteConfig,
    speculative_graph_rewrite,
)
from .orthogonal import (
    OrthogonalRotationTransform,
    build_random_orthogonal_matrix,
)
from .rotation import RotationAbsorbTransform, preflight_hadamard_kernel
from .paroquant import (
    ParoQuantOnlineRotation,
    ParoQuantTransform,
    build_pairwise_givens_matrix,
    compute_closed_form_givens_angles,
    optimize_givens_angles,
    pair_channels_by_energy,
)
from .freeact import (
    FreeActDynamicProjection,
    FreeActTransform,
    compute_subspace_projection,
    derive_decoupled_transformations,
)

from .config import (
    GraphTransformConfig,
    SingleTransformConfig,
    parse_graph_transform_config,
)
from .registry import (
    available_graph_transforms,
    build_graph_transform,
    canonical_transform_name,
    is_known_graph_transform,
    register_graph_transform,
)
from .patterns import (
    ActivationQuantTransform,
    DequantGemmTransform,
    FusedActivationQuant,
    FusedDequantGemmLinear,
    FusedNormQuant,
    NormQuantTransform,
)

__all__ = [
    "ActivationQuantTransform",
    "DequantGemmTransform",
    "FreeActDynamicProjection",
    "FreeActTransform",
    "FusedActivationQuant",
    "FusedDequantGemmLinear",
    "FusedNormQuant",
    "GraphQuantTransform",
    "GraphTransformConfig",
    "NormQuantTransform",
    "OrthogonalRotationTransform",
    "ParoQuantOnlineRotation",
    "ParoQuantTransform",
    "RewriteTransactionReport",
    "RotationAbsorbTransform",
    "SingleTransformConfig",
    "SpeculativeRewriteConfig",
    "TransformPlan",
    "TransformReport",
    "apply_graph_transforms",
    "available_graph_transforms",
    "build_graph_transform",
    "build_pairwise_givens_matrix",
    "build_random_orthogonal_matrix",
    "canonical_transform_name",
    "compute_closed_form_givens_angles",
    "compute_subspace_projection",
    "derive_decoupled_transformations",
    "is_known_graph_transform",
    "optimize_givens_angles",
    "pair_channels_by_energy",
    "parse_graph_transform_config",
    "preflight_hadamard_kernel",
    "register_graph_transform",
    "speculative_graph_rewrite",
]
