"""Compatibility shim -> shared.kernels.registry (with Loop30 ops registered)."""

import models.loop30.kernels  # noqa: F401
from shared.kernels.registry import *  # noqa: F401, F403
