"""Project Hula model registry — dispatches checkpoints cleanly by architecture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from shared.kernels.registry import KernelConfig
from shared.model_api import MANTIS_ARCHES, RAPTOR_ARCHES


def detect_arch(ckpt: dict[str, Any]) -> str:
    """Detect model architecture from checkpoint metadata (defaults to 'loop30' for legacy ckpts)."""
    if "arch" in ckpt:
        return str(ckpt["arch"])
    mcfg = ckpt.get("model_config", {})
    if "arch" in mcfg:
        return str(mcfg["arch"])
    if "probe_bottleneck" in mcfg or "update_bottleneck" in mcfg:
        return "probeloop50"
    return "loop30"


def load_model_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str,
    kernel_backend: str = "torch",
) -> tuple[Any, dict[str, Any]]:
    """Load a trusted Hula checkpoint using its saved architecture and configuration."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    arch = detect_arch(ckpt)
    kernels = KernelConfig(default=kernel_backend)  # type: ignore[arg-type]

    if arch == "loop30":
        from models.loop30.config import Loop30ModelConfig
        from models.loop30.model import Loop30Transformer

        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        mcfg = Loop30ModelConfig(**mcfg_dict)
        model = Loop30Transformer(mcfg, kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    if arch == "probeloop50":
        from models.probeloop50.config import ProbeLoop50ModelConfig
        from models.probeloop50.model import ProbeLoop50Transformer

        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        mcfg = ProbeLoop50ModelConfig(**mcfg_dict)
        model = ProbeLoop50Transformer(mcfg, kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    if arch == "gecko50":
        from models.gecko50.config import Gecko50ModelConfig
        from models.gecko50.model import Gecko50Transformer

        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        mcfg = Gecko50ModelConfig(**mcfg_dict)
        model = Gecko50Transformer(mcfg, kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    if arch == "shrew16":
        from models.shrew16.config import Shrew16ModelConfig
        from models.shrew16.model import Shrew16Transformer

        if kernel_backend == "custom":
            kernels = KernelConfig(default="torch", overrides={"micro_moe_decode": "custom"})
        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        mcfg = Shrew16ModelConfig(**mcfg_dict)
        model = Shrew16Transformer(mcfg, kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    if arch == "trapdoor24":
        from models.trapdoor24.config import Trapdoor24ModelConfig
        from models.trapdoor24.model import Trapdoor24Transformer

        if kernel_backend == "custom":
            kernels = KernelConfig(
                default="torch",
                overrides={
                    "trapdoor_sinkhorn": "custom",
                    "trapdoor_mhc_scatter_combine": "custom",
                    "trapdoor_mhc_mix_writeback": "custom",
                    "trapdoor_moe_decode": "custom",
                },
            )
        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        mcfg = Trapdoor24ModelConfig(**mcfg_dict)
        model = Trapdoor24Transformer(mcfg, kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    if arch in MANTIS_ARCHES:
        from models.mantis_turbo.config import MantisTurboModelConfig
        from models.mantis_turbo.model import MantisTurboTransformer

        if kernel_backend == "custom":
            if arch == "kestrel50":
                from models.kestrel50.train import kestrel50_custom_kernels

                kernels = kestrel50_custom_kernels()
            elif arch == "chameleon38":
                from models.chameleon38.train import chameleon38_custom_kernels

                kernels = chameleon38_custom_kernels()
            elif arch == "termite35":
                from models.termite35.train import termite35_custom_kernels

                kernels = termite35_custom_kernels()
            elif arch == "weaver29":
                from models.weaver29.train import weaver29_custom_kernels

                kernels = weaver29_custom_kernels()
            elif arch == "nautilus24":
                from models.nautilus24.train import nautilus24_custom_kernels

                kernels = nautilus24_custom_kernels()
            elif arch == "firefly27":
                from models.firefly27.train import firefly27_custom_kernels

                kernels = firefly27_custom_kernels()
            elif arch == "cuttlefish31":
                from models.cuttlefish31.train import cuttlefish31_custom_kernels

                kernels = cuttlefish31_custom_kernels()
            elif arch == "scorpion32":
                from models.scorpion32.train import scorpion32_custom_kernels

                kernels = scorpion32_custom_kernels()
            elif arch == "portia28":
                from models.portia28.train import portia28_custom_kernels

                kernels = portia28_custom_kernels()
            elif arch == "sidewinder36":
                from models.sidewinder36.train import sidewinder36_custom_kernels

                kernels = sidewinder36_custom_kernels()
            elif arch == "pistolshrimp26":
                from models.pistolshrimp26.train import pistolshrimp26_custom_kernels

                kernels = pistolshrimp26_custom_kernels()
            elif arch == "archerfish33":
                from models.archerfish33.train import archerfish33_custom_kernels

                kernels = archerfish33_custom_kernels()
            elif arch == "bombardier30":
                from models.bombardier30.train import bombardier30_custom_kernels

                kernels = bombardier30_custom_kernels()
            elif arch == "osprey50":
                from models.osprey50.model import osprey50_custom_kernels

                kernels = osprey50_custom_kernels()
            else:
                from models.mantis50.cli import custom_kernels

                kernels = custom_kernels(dense_decode=arch not in RAPTOR_ARCHES)
        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        if arch == "kestrel50":
            from models.kestrel50 import (
                Kestrel50ModelConfig,
                Kestrel50Transformer,
            )

            model = Kestrel50Transformer(Kestrel50ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "chameleon38":
            from models.chameleon38 import (
                Chameleon38ModelConfig,
                Chameleon38Transformer,
            )

            model = Chameleon38Transformer(Chameleon38ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "termite35":
            from models.termite35 import (
                Termite35ModelConfig,
                Termite35Transformer,
            )

            model = Termite35Transformer(Termite35ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "weaver29":
            from models.weaver29 import (
                Weaver29ModelConfig,
                Weaver29Transformer,
            )

            model = Weaver29Transformer(Weaver29ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "nautilus24":
            from models.nautilus24 import (
                Nautilus24ModelConfig,
                Nautilus24Transformer,
            )

            model = Nautilus24Transformer(Nautilus24ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "firefly27":
            from models.firefly27 import (
                Firefly27ModelConfig,
                Firefly27Transformer,
            )

            model = Firefly27Transformer(Firefly27ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "cuttlefish31":
            from models.cuttlefish31 import (
                Cuttlefish31ModelConfig,
                Cuttlefish31Transformer,
            )

            model = Cuttlefish31Transformer(Cuttlefish31ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "scorpion32":
            from models.scorpion32 import (
                Scorpion32ModelConfig,
                Scorpion32Transformer,
            )

            model = Scorpion32Transformer(Scorpion32ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "portia28":
            from models.portia28 import (
                Portia28ModelConfig,
                Portia28Transformer,
            )

            model = Portia28Transformer(Portia28ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "sidewinder36":
            from models.sidewinder36 import (
                Sidewinder36ModelConfig,
                Sidewinder36Transformer,
            )

            model = Sidewinder36Transformer(Sidewinder36ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "pistolshrimp26":
            from models.pistolshrimp26 import (
                PistolShrimp26ModelConfig,
                PistolShrimp26Transformer,
            )

            model = PistolShrimp26Transformer(PistolShrimp26ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "archerfish33":
            from models.archerfish33 import (
                Archerfish33ModelConfig,
                Archerfish33Transformer,
            )

            model = Archerfish33Transformer(Archerfish33ModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "bombardier30":
            from models.bombardier30 import (
                Bombardier30ModelConfig,
                Bombardier30Transformer,
            )

            # Bombardier runs inner autograd.grad() during eval; never leave parameters as inference tensors.
            with torch.inference_mode(False):
                model = Bombardier30Transformer(Bombardier30ModelConfig(**mcfg_dict), kernels).to(device)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                model.eval()
            return model, ckpt
        elif arch == "mantis_prime":
            from models.mantis_prime import (
                MantisPrimeModelConfig,
                MantisPrimeTransformer,
            )

            model = MantisPrimeTransformer(MantisPrimeModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "mantis_raptor":
            from models.mantis_raptor import (
                MantisRaptorModelConfig,
                MantisRaptorTransformer,
            )

            model = MantisRaptorTransformer(MantisRaptorModelConfig(**mcfg_dict), kernels).to(device)
        elif arch == "mantis_raptor_split":
            from models.mantis_raptor_split import (
                MantisRaptorSplitModelConfig,
                MantisRaptorSplitTransformer,
            )

            model = MantisRaptorSplitTransformer(
                MantisRaptorSplitModelConfig(**mcfg_dict), kernels
            ).to(device)
        elif arch == "mantis_raptor_asymmetric":
            from models.mantis_raptor_asymmetric import (
                MantisRaptorAsymmetricModelConfig,
                MantisRaptorAsymmetricTransformer,
            )

            model = MantisRaptorAsymmetricTransformer(
                MantisRaptorAsymmetricModelConfig(**mcfg_dict), kernels
            ).to(device)
        elif arch == "mantis_raptor_adaptive":
            from models.mantis_raptor_adaptive import (
                MantisRaptorAdaptiveModelConfig,
                MantisRaptorAdaptiveTransformer,
            )

            model = MantisRaptorAdaptiveTransformer(
                MantisRaptorAdaptiveModelConfig(**mcfg_dict), kernels
            ).to(device)
        elif arch == "mantis_raptor_memory":
            from models.mantis_raptor_memory import (
                MantisRaptorMemoryModelConfig,
                MantisRaptorMemoryTransformer,
            )

            model = MantisRaptorMemoryTransformer(
                MantisRaptorMemoryModelConfig(**mcfg_dict), kernels
            ).to(device)
        elif arch == "osprey50":
            from models.osprey50 import (
                Osprey50ModelConfig,
                Osprey50Transformer,
            )

            model = Osprey50Transformer(
                Osprey50ModelConfig(**mcfg_dict), kernels
            ).to(device)
        elif arch == "mantis_hive":
            from models.mantis_hive.config import MantisHiveModelConfig
            from models.mantis_hive.model import MantisHiveTransformer

            model = MantisHiveTransformer(MantisHiveModelConfig(**mcfg_dict), kernels).to(device)
        else:
            model = MantisTurboTransformer(MantisTurboModelConfig(**mcfg_dict), kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    if arch == "kestrel25":
        from models.kestrel25.config import Kestrel25ModelConfig
        from models.kestrel25.model import Kestrel25Transformer

        if kernel_backend == "custom":
            kernels = KernelConfig(
                default="torch",
                overrides={
                    "trapdoor_sinkhorn": "custom",
                    "trapdoor_mhc_scatter_combine": "custom",
                    "trapdoor_mhc_mix_writeback": "custom",
                    "kestrel_film_swiglu": "custom",
                },
            )
        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        mcfg = Kestrel25ModelConfig(**mcfg_dict)
        model = Kestrel25Transformer(mcfg, kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    if arch == "gemma48":
        from models.gemma48.config import Gemma48ModelConfig
        from models.gemma48.model import Gemma48Transformer

        mcfg_dict = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
        mcfg = Gemma48ModelConfig(**mcfg_dict)
        model = Gemma48Transformer(mcfg, kernels).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        return model, ckpt

    raise ValueError(f"Unknown model architecture in checkpoint {ckpt_path}: {arch}")
