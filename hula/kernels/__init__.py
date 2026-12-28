"""Compatibility shim -> shared.kernels & models.loop30.kernels."""

import models.loop30.kernels  # noqa: F401
from shared.kernels.registry import (
    get_op,
    list_custom_kernels,
    register_custom_kernel,
)

__all__ = ["get_op", "list_custom_kernels", "register_custom_kernel"]
