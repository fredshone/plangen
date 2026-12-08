"""Training checkpoints and inference bundles -> samplers, without the training
stack (no lightning or wandb).

A bundle is a directory with:
  bundle.json  format/plangen version, model name, sampler kwargs, plan
               encoder state and label encoder state (the label schema)
  weights.pt   sampler state dict, loadable with weights_only
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from plangen import __version__
from plangen.encoding import PlanEncoder, TableEncoder
from plangen.models import SAMPLERS, Sampler
from plangen.models.sampler import CHECKPOINT_KEY

FORMAT_VERSION = 1
READABLE_FORMATS = (1,)
METADATA = "bundle.json"
WEIGHTS = "weights.pt"
# key under which Lightning stores PlanDataModule.state_dict() in checkpoints
DATAMODULE_KEY = "PlanDataModule"

Loaded = tuple[Sampler, PlanEncoder, TableEncoder]


def load_checkpoint(path: Path | str, device: str = "cpu") -> Loaded:
    """Sampler and data encoders from a training checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    return _sampler(checkpoint).to(device), *_encoders(checkpoint[DATAMODULE_KEY])


def export_bundle(checkpoint_path: Path | str, out_dir: Path | str) -> Path:
    """Write an inference bundle from a training checkpoint."""
    checkpoint_path, out_dir = Path(checkpoint_path), Path(out_dir)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    info = checkpoint[CHECKPOINT_KEY]
    encoders = checkpoint[DATAMODULE_KEY]
    metadata: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "plangen_version": __version__,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_checkpoint": checkpoint_path.name,
        "global_step": checkpoint.get("global_step"),
        "model": info["model"],
        "sampler": info["kwargs"],
        "plan_encoder": encoders["plan_encoder"],
        "label_encoder": encoders["label_encoder"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / METADATA).write_text(json.dumps(metadata, indent=2) + "\n")
    torch.save(_sampler(checkpoint).state_dict(), out_dir / WEIGHTS)
    return out_dir


def load_bundle(path: Path | str, device: str = "cpu") -> tuple[*Loaded, dict]:
    """Sampler, data encoders and metadata from a bundle directory."""
    metadata = json.loads((Path(path) / METADATA).read_text())
    if metadata.get("format_version") not in READABLE_FORMATS:
        raise ValueError(
            f"Unsupported bundle format {metadata.get('format_version')!r}; "
            f"this plangen reads formats {list(READABLE_FORMATS)}"
        )
    sampler = SAMPLERS[metadata["model"]](**metadata["sampler"])
    weights = torch.load(Path(path) / WEIGHTS, map_location=device, weights_only=True)
    sampler.load_state_dict(weights)
    return sampler.to(device).eval(), *_encoders(metadata), metadata


def _sampler(checkpoint: dict[str, Any]) -> Sampler:
    info = checkpoint[CHECKPOINT_KEY]
    sampler = SAMPLERS[info["model"]](**info["kwargs"])
    prefix = info["prefix"]
    sampler.load_state_dict(
        {
            k.removeprefix(prefix): v
            for k, v in checkpoint["state_dict"].items()
            if k.startswith(prefix)
        }
    )
    return sampler.eval()


def _encoders(state: dict[str, Any]) -> tuple[PlanEncoder, TableEncoder]:
    return (
        PlanEncoder.from_state(state["plan_encoder"]),
        TableEncoder.from_state(state["label_encoder"]),
    )
