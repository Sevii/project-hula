"""Post-training evaluation uses the pretraining validation cohort."""

import pytest
import torch

from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.eval import validation_config


@pytest.mark.parametrize("mix", ["v2_1b", "v3_1b"])
def test_posttraining_validation_config(tmp_path, mix):
    cfg = Kestrel25TrainConfig(seed=1234, val_batches=7)
    cfg.apply_data_mix(mix)
    base = {
        "arch": "kestrel25",
        "model_config": cfg.model.to_dict(),
        "train_config": cfg.to_dict(),
        "manifest_sha256": "pinned" if mix == "v3_1b" else None,
    }
    checkpoint = tmp_path / "base.pt"
    torch.save(base, checkpoint)
    aligned = {**base, "train_config": {"init_from": str(checkpoint)}}
    del aligned["manifest_sha256"]
    assert validation_config(base, None) == (cfg, base["manifest_sha256"])
    assert validation_config(aligned, checkpoint) == (cfg, base["manifest_sha256"])
    with pytest.raises(ValueError, match="requires --pretrain-ckpt"):
        validation_config(aligned, None)
    with pytest.raises(ValueError, match="already define"):
        validation_config(base, checkpoint)
    with pytest.raises(ValueError, match="configs differ"):
        validation_config({**aligned, "model_config": {}}, checkpoint)
