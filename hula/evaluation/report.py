"""Compatibility shim -> shared.evaluation.report (preserves module identity for monkeypatching)."""

import sys

import shared.evaluation.report as _impl

sys.modules[__name__] = _impl
