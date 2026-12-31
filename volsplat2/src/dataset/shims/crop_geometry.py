"""What the crop shim does to intrinsics, computed without the pixels.

This belongs next to `crop_shim.rescale_and_crop`, and cannot live there.
`src/dataset/shims/crop_shim.py` is a sealed implementation asset of
dl3dv-matched-v1: `assets/dl3dv_matched_v1/source_protocol_manifest.v1.json`
pins its size and its sha256, and every sealed evaluation re-verifies both
before it reads a single record.  Adding a function to that file changes the
bytes and the whole protocol refuses to run, which is what report 20.288.2
records happening.  So the arithmetic is restated here, and
`tests/test_training_overlap_rule.py` asserts it agrees with the shim's own
output on every bucket the delivery arm draws into.  The duplication is
deliberate and the test is what makes it safe.
"""

import torch
from jaxtyping import Float
from torch import Tensor


def crop_adjusted_intrinsics(
    intrinsics: Float[Tensor, "*#batch 3 3"],
    source_shape: tuple[int, int],
    shape: tuple[int, int],
) -> Float[Tensor, "*#batch 3 3"]:
    """What `rescale_and_crop` would do to these intrinsics, without the images.

    The sidecar intrinsics a sample carries describe the *stored* frame; the
    model receives the frame the shim produces, and the two differ whenever the
    stored aspect ratio is not the requested one.  On DL3DV at 540x960 drawn
    into any of the delivery arm's 1.875 buckets the difference is a 5.47%
    narrowing of the vertical field, small but enough that a geometric admission
    rule applied to the first set of numbers does not hold on the second.
    Anything that must reason about what the model will actually see, before
    paying to decode it, goes through here so it reasons about the same
    intrinsics.

    The rescale is a function of the two shapes alone, so no pixel is touched.
    """

    h_in, w_in = source_shape
    h_out, w_out = shape
    if h_out > h_in or w_out > w_in:
        raise ValueError(f"crop shim cannot enlarge {source_shape} to {shape}")

    scale_factor = max(h_out / h_in, w_out / w_in)
    h_scaled = round(h_in * scale_factor)
    w_scaled = round(w_in * scale_factor)

    row = (h_scaled - h_out) // 2
    col = (w_scaled - w_out) // 2

    adjusted = intrinsics.clone()
    adjusted[..., 0, 0] = adjusted[..., 0, 0] * w_scaled / w_out
    adjusted[..., 1, 1] = adjusted[..., 1, 1] * h_scaled / h_out
    adjusted[..., 0, 2] = (adjusted[..., 0, 2] * w_scaled - col) / w_out
    adjusted[..., 1, 2] = (adjusted[..., 1, 2] * h_scaled - row) / h_out
    return adjusted
