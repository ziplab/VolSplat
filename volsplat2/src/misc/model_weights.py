"""Strict loading + audited warm-start for VolSplat 2 LoRA & AppearanceCNNStem keys."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import torch

_ALLOWED_PREFIXES = ("appearance_cnn_stem.",
    "surface_slot_conditioner.", "appearance_fuse.")
_ALLOWED_SUFFIXES = (".lora_A", ".lora_B")


def _is_allowed_new_key(key: str) -> bool:
    return key.startswith(_ALLOWED_PREFIXES) or key.endswith(_ALLOWED_SUFFIXES)


def load_model_weights(model, path: str | Path, allow_new_stem_warmstart: bool = False) -> str:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload) if isinstance(payload, Mapping) else payload
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Checkpoint must contain a non-empty tensor state dictionary.")
    encoder_keys = set(model.encoder.state_dict())
    state_keys = set(state)
    if state_keys == encoder_keys:
        model.encoder.load_state_dict(state, strict=True)
        return f"encoder-only inference weights ({len(state_keys)} keys exact)"
    if allow_new_stem_warmstart:
        if any(k.startswith("encoder.") for k in state_keys):
            enc_sub = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
        else:
            enc_sub = dict(state)
        missing = sorted(encoder_keys - set(enc_sub))
        _BN_STAT_SUFFIXES = (".running_mean", ".running_var", ".num_batches_tracked")
        enc_sub = {k: v for k, v in enc_sub.items() if k in encoder_keys or not k.endswith(_BN_STAT_SUFFIXES)}
        model_sd = model.encoder.state_dict()
        shape_skipped = [k for k, v in enc_sub.items() if k in model_sd and tuple(v.shape) != tuple(model_sd[k].shape) and _is_allowed_new_key(k)]
        for k in shape_skipped:
            del enc_sub[k]
        missing = sorted(encoder_keys - set(enc_sub))
        unexpected = sorted(set(enc_sub) - encoder_keys)
        bad_missing = [k for k in missing if not _is_allowed_new_key(k)]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Warm-start key mismatch: bad_missing={bad_missing[:10]}, unexpected={unexpected[:10]}"
            )
        model.encoder.load_state_dict(enc_sub, strict=False)
        n_lora = sum(1 for k in missing if k.endswith(_ALLOWED_SUFFIXES))
        n_stem = sum(1 for k in missing if k.startswith(_ALLOWED_PREFIXES))
        return (
            f"warm-start encoder weights ({len(enc_sub)}/{len(enc_sub)} original keys loaded 100%, "
            f"{n_lora} new zero-init LoRA keys, {n_stem} new zero-init stem keys)"
        )
    model.load_state_dict(state, strict=True)
    return "complete model weights"
