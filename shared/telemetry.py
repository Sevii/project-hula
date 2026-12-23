"""Flushed JSONL telemetry, pynvml GPU stats, grad-group norms, and optional TensorBoard mirror."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

try:
    import pynvml

    _HAS_NVML = True
except Exception:
    pynvml = None  # type: ignore[assignment]
    _HAS_NVML = False


class GpuMonitor:
    """Low-overhead NVML + PyTorch VRAM monitor."""

    def __init__(self, device_index: int = 0) -> None:
        self.handle = None
        if _HAS_NVML and torch.cuda.is_available():
            try:
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            except Exception:
                self.handle = None

    def sample(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if torch.cuda.is_available():
            out["vram_alloc_mib"] = torch.cuda.memory_allocated() / (1024**2)
            out["vram_peak_mib"] = torch.cuda.max_memory_allocated() / (1024**2)
            out["vram_total_mib"] = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        if self.handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                temp = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
                pwr = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                limit = pynvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000.0
                out["gpu_util_pct"] = float(util.gpu)
                out["gpu_temp_c"] = float(temp)
                out["gpu_power_w"] = float(pwr)
                out["gpu_power_limit_w"] = float(limit)
            except Exception:
                pass
        return out


def compute_group_grad_norms(
    model: torch.nn.Module,
    extra_rules: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, float]:
    """Compute separate L2 grad norms for embeddings, in/out blocks, core blocks, and model-specific modules.

    By default buckets `core_gates` / `local_kv_head_bias` into `gates` and
    `probe_controller` / `update_controller` into `controllers` when present.
    """
    buckets: dict[str, list[torch.Tensor]] = {
        "embed": [],
        "in_out": [],
        "core": [],
        "gates": [],
    }
    rules: dict[str, tuple[str, ...]] = extra_rules or {}
    for bucket_name in rules:
        buckets.setdefault(bucket_name, [])

    has_controllers = any(
        ("probe_controller" in n or "update_controller" in n) for n, _ in model.named_parameters()
    )
    if has_controllers and "controllers" not in buckets:
        buckets["controllers"] = []

    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        sq = g.pow(2).sum()

        matched = False
        for bucket_name, substrings in rules.items():
            if any(sub in name for sub in substrings):
                buckets[bucket_name].append(sq)
                matched = True
                break
        if matched:
            continue

        if "tok_emb" in name:
            buckets["embed"].append(sq)
        elif "core_gates" in name or "local_kv_head_bias" in name:
            buckets["gates"].append(sq)
        elif "probe_controller" in name or "update_controller" in name:
            buckets.setdefault("controllers", []).append(sq)
        elif "core_blocks" in name or "core_p2_norms" in name or "mem_norm" in name:
            buckets["core"].append(sq)
        else:
            buckets["in_out"].append(sq)

    return {
        k: float(torch.stack(v).sum().sqrt().item()) if v else 0.0
        for k, v in buckets.items()
    }


class TelemetryLogger:
    """Append-only flushed JSONL writer (with optional TensorBoard scalar mirror)."""

    def __init__(
        self,
        run_dir: Path,
        config_dict: dict[str, Any],
        enable_tensorboard: bool = False,
    ) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.evals_path = self.run_dir / "evals.jsonl"
        self.config_path = self.run_dir / "config.json"

        meta = {
            **config_dict,
            "created_at": time.time(),
        }
        self.config_path.write_text(json.dumps(meta, indent=2))
        self._metrics_fh = self.metrics_path.open("a", encoding="utf-8")
        self._evals_fh = self.evals_path.open("a", encoding="utf-8")
        self._tb = None
        if enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb = SummaryWriter(log_dir=str(self.run_dir / "tb"))
            except Exception:
                self._tb = None

    def log_step(self, record: dict[str, Any]) -> None:
        record = {"ts": time.time(), **record}
        self._metrics_fh.write(json.dumps(record) + "\n")
        self._metrics_fh.flush()
        if self._tb is not None and "step" in record:
            step = int(record["step"])
            for k in ("train_loss", "val_loss", "lr", "grad_norm", "tok_per_sec", "tflops"):
                if k in record and isinstance(record[k], (int, float)):
                    self._tb.add_scalar(f"train/{k}", record[k], step)

    def log_eval(self, record: dict[str, Any]) -> None:
        record = {"ts": time.time(), **record}
        self._evals_fh.write(json.dumps(record) + "\n")
        self._evals_fh.flush()

    def close(self) -> None:
        self._metrics_fh.close()
        self._evals_fh.close()
        if self._tb is not None:
            self._tb.close()
