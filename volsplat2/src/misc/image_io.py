import io
import shutil
import tempfile
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from matplotlib.figure import Figure
from PIL import Image
from torch import Tensor

FloatImage = Union[
    Float[Tensor, "height width"],
    Float[Tensor, "channel height width"],
    Float[Tensor, "batch channel height width"],
]


def fig_to_image(
    fig: Figure,
    dpi: int = 100,
    device: torch.device = torch.device("cpu"),
) -> Float[Tensor, "3 height width"]:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="raw", dpi=dpi)
    buffer.seek(0)
    data = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    h = int(fig.bbox.bounds[3])
    w = int(fig.bbox.bounds[2])
    data = rearrange(data, "(h w c) -> c h w", h=h, w=w, c=4)
    buffer.close()
    return (torch.tensor(data, device=device, dtype=torch.float32) / 255)[:3]


def prep_image(image: FloatImage) -> UInt8[np.ndarray, "height width channel"]:
    # Handle batched images.
    if image.ndim == 4:
        image = rearrange(image, "b c h w -> c h (b w)")

    # Handle single-channel images.
    if image.ndim == 2:
        image = rearrange(image, "h w -> () h w")

    # Ensure that there are 3 or 4 channels.
    channel, _, _ = image.shape
    if channel == 1:
        image = repeat(image, "() h w -> c h w", c=3)
    assert image.shape[0] in (3, 4)

    image = (image.detach().clip(min=0, max=1) * 255).type(torch.uint8)
    return rearrange(image, "c h w -> h w c").cpu().numpy()


def save_image(
    image: FloatImage,
    path: Union[Path, str],
) -> None:
    """Save an image. Assumed to be in range 0-1."""

    # Create the parent directory if it doesn't already exist.
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)

    # Save the image.
    Image.fromarray(prep_image(image)).save(path)


def load_image(
    path: Union[Path, str],
) -> Float[Tensor, "3 height width"]:
    return tf.ToTensor()(Image.open(path))[:3]


def _pad_frame_to_even(frame: UInt8[np.ndarray, "height width channel"]):
    """H.264 in yuv420p needs even dimensions; replicate the last row/column.

    Padding rather than resizing keeps every pixel the renderer produced where
    the renderer put it, which is the point of a qualitative video.
    """
    height, width = frame.shape[:2]
    pad = ((0, height % 2), (0, width % 2), (0, 0))
    if height % 2 == 0 and width % 2 == 0:
        return frame
    return np.pad(frame, pad, mode="edge")


def has_moov_index(path: Union[Path, str]) -> bool:
    """Does this mp4 carry a `moov` box, without which nothing can play it.

    An mp4 is a sequence of length-prefixed boxes.  The compressed frames live
    in `mdat` and the index that says how to decode them -- the track table,
    the frame offsets, and the H.264 SPS/PPS inside `avcC` -- lives in `moov`.
    A file with `mdat` and no `moov` looks the right size and is worthless: no
    player can find a single frame in it, and the bitstream cannot even be
    remuxed afterwards because the parameter sets were only ever going to be
    written into the index.

    Scanned as a box walk rather than a substring search, so the four bytes
    `moov` appearing by chance inside compressed video data cannot pass this.
    """

    data = Path(path).read_bytes()
    offset = 0
    while offset + 8 <= len(data):
        size = int.from_bytes(data[offset : offset + 4], "big")
        kind = data[offset + 4 : offset + 8]
        if kind == b"moov":
            return True
        # Size 0 means "to end of file", which is how ffmpeg leaves `mdat`
        # when it could not seek back to patch the real length.  Nothing can
        # follow it, so the walk is over and there was no index.
        if size < 8:
            return False
        offset += size
    return False


def write_video_frames(
    frames: list[UInt8[np.ndarray, "height width channel"]],
    path: Union[Path, str],
    fps: int = 30,
) -> None:
    """Encode already-prepared uint8 frames to H.264.

    This goes through imageio's bundled ffmpeg rather than scikit-video's,
    because scikit-video looks for ffmpeg on PATH and this host has none --
    `save_video` raised on every call until 2026-08-22.  imageio-ffmpeg ships
    its own binary, so a video no longer depends on the machine.

    THE ENCODE HAPPENS ON LOCAL DISK AND THE FINISHED FILE IS THEN COPIED.
    ffmpeg's mp4 muxer writes `moov` in the trailer, after seeking backwards
    to patch `mdat`'s length, and the network filesystem mount that holds `outputs/`
    refuses that seek: "Error writing trailer: Operation not supported".
    Encoding straight onto the mount therefore produced ftyp, free, mdat and
    no index at all -- files of plausible size that no player will open.  A
    copy is a forward-only write, which the mount does support.  Every video
    written under this arm before 2026-08-23 has that defect and cannot be
    repaired, because the SPS and PPS a decoder needs were only ever destined
    for the `moov` that was never written.
    """
    import imageio.v2 as imageio  # imported lazily: it starts an ffmpeg probe

    if not frames:
        raise ValueError(f"refusing to write a video with no frames: {path}")
    shapes = {frame.shape for frame in frames}
    if len(shapes) != 1:
        raise ValueError(f"every video frame must have one shape, got {shapes}")

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="volsplat_video_") as scratch:
        local = Path(scratch) / (path.stem + ".mp4")
        imageio.mimwrite(
            str(local),
            [_pad_frame_to_even(frame) for frame in frames],
            format="FFMPEG",
            fps=int(fps),
            codec="libx264",
            # 1 disables imageio's own resize-to-a-multiple-of-16; the padding
            # above is what makes the dimensions legal.
            macro_block_size=1,
            pixelformat="yuv420p",
            # faststart moves `moov` in front of `mdat` so a browser can start
            # playing from the first bytes instead of needing the whole file.
            output_params=["-crf", "23", "-movflags", "+faststart"],
        )
        # Raise here rather than ship another silent 146 kB of nothing.  If
        # TMPDIR is ever itself pointed at the mount this is the line that
        # says so, at the first validation step instead of at the end of a
        # hundred and fifty thousand.
        if not has_moov_index(local):
            raise RuntimeError(
                f"ffmpeg wrote no moov index for {path}; the scratch directory "
                f"{local.parent} is probably not a seekable local filesystem"
            )
        shutil.copyfile(local, path)


def save_video(
    images: list[FloatImage],
    path: Union[Path, str],
    fps: None | int = None
) -> None:
    """Save a list of images, each assumed to be in range 0-1, as a video."""

    write_video_frames(
        [prep_image(image) for image in images],
        path,
        fps=30 if fps is None else fps,
    )
