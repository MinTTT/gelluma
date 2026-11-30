"""Image loading for gel images.

Supported inputs are anything Pillow can open (TIFF, PNG, JPEG, BMP, ...).
Single-page colour files become ``(y, x, channel)`` arrays; multi-page TIFFs
are treated as a stack of frames ``(frame, y, x)``.  Data is kept as float32 to
keep the numeric pipeline simple while the original dtype is remembered for
saturation checks (12-bit acquisitions stored in 16-bit containers are common).
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

_UINT8_MAX = 255.0
_UINT16_MAX = 65535.0
#: Values at or below this are assumed to be 12-bit data in a 16-bit container.
_TWELVE_BIT_MAX = 4095.0
_FOURTEEN_BIT_MAX = 16383.0


@dataclass
class GelImage:
    """A loaded gel image plus the metadata needed by the rest of the app.

    Attributes
    ----------
    data:
        ``(y, x)`` for single-channel images, ``(y, x, c)`` for colour images
        and ``(frame, y, x)`` for multi-page stacks.  Always ``float32``.
    bit_depth:
        Bits per sample of the stored file (8, 16, ...).
    """

    data: np.ndarray
    bit_depth: int
    name: str
    metadata: dict[str, str] = field(default_factory=dict)
    is_stack: bool = False
    orig_dtype: str = "uint16"

    # ---------------------------------------------------------------- shapes
    @property
    def is_multichannel(self) -> bool:
        return self.data.ndim == 3 and not self.is_stack

    @property
    def n_channels(self) -> int:
        if self.is_multichannel:
            return int(self.data.shape[2])
        return 1

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0]) if self.is_stack else 1

    @property
    def height(self) -> int:
        """Rows of the image plane (``y``)."""
        if self.is_stack:
            plane = self.data[0]
            return int(plane.shape[-2] if plane.ndim == 3 else plane.shape[0])
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        """Columns of the image plane (``x``)."""
        if self.is_stack:
            plane = self.data[0]
            return int(plane.shape[-1] if plane.ndim == 3 else plane.shape[1])
        return int(self.data.shape[1])

    # ----------------------------------------------------------------- access
    def view(self, channel: int = 0, frame: int = 0) -> np.ndarray:
        """Return one ``(y, x)`` plane as float32."""
        if self.is_stack:
            idx = int(np.clip(frame, 0, self.data.shape[0] - 1))
            plane = self.data[idx]
            if plane.ndim == 3:  # colour frames
                plane = plane[:, :, int(np.clip(channel, 0, plane.shape[2] - 1))]
            return plane
        if self.data.ndim == 2:
            return self.data
        idx = int(np.clip(channel, 0, self.data.shape[2] - 1))
        return self.data[:, :, idx]

    def stack_max(self) -> np.ndarray:
        """Pixel-wise maximum over channels/frames (used for saturation)."""
        if self.is_stack:
            if self.data.ndim == 4:  # (frame, y, x, channel)
                return self.data.max(axis=(0, 3))
            return self.data.max(axis=0)
        if self.data.ndim == 2:
            return self.data
        return self.data.max(axis=2)

    # ------------------------------------------------------------ intensities
    def saturation_level(self) -> float:
        """Best guess of the value at which the detector clipped."""
        obs = float(self.stack_max().max())
        if np.dtype(self.orig_dtype) == np.uint8:
            return _UINT8_MAX
        if obs <= _TWELVE_BIT_MAX:
            return _TWELVE_BIT_MAX
        if obs <= _FOURTEEN_BIT_MAX:
            return _FOURTEEN_BIT_MAX
        return _UINT16_MAX

    def saturation_fraction(self, level: float | None = None) -> float:
        lvl = self.saturation_level() if level is None else float(level)
        if lvl <= 0:
            return 0.0
        return float(np.mean(self.stack_max() >= lvl - 1e-6))

    # --------------------------------------------------------------- summary
    def summary(self) -> dict[str, Any]:
        plane = self.view()
        return {
            "name": self.name,
            "height": self.height,
            "width": self.width,
            "channels": self.n_channels,
            "frames": self.n_frames,
            "bit_depth": self.bit_depth,
            "dtype": self.orig_dtype,
            "min": float(plane.min()),
            "max": float(plane.max()),
            "mean": float(plane.mean()),
            "saturation_level": self.saturation_level(),
            "saturated_fraction": self.saturation_fraction(),
        }

    def copy_with(self, data: np.ndarray) -> "GelImage":
        return GelImage(
            data=np.asarray(data, dtype=np.float32),
            bit_depth=self.bit_depth,
            name=self.name,
            metadata=dict(self.metadata),
            is_stack=False,
            orig_dtype=self.orig_dtype,
        )


def _flatten_tag_value(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", "replace")
        except Exception:  # pragma: no cover - defensive
            text = repr(value)
        return text.strip().strip("\x00")[:300]
    if isinstance(value, tuple):
        if len(value) > 12:
            head = ", ".join(str(v) for v in value[:12])
            return f"({head}, ... {len(value)} values)"
        return "(" + ", ".join(str(v) for v in value) + ")"
    return str(value)[:300]


def _image_metadata(img: Image.Image) -> dict[str, str]:
    meta: dict[str, str] = {}
    for key, value in (getattr(img, "tag_v2", None) or {}).items():
        try:
            meta[f"tag_{key}"] = _flatten_tag_value(value)
        except Exception:  # pragma: no cover - defensive
            continue
    for key, value in (getattr(img, "info", None) or {}).items():
        if isinstance(value, (str, int, float, tuple)):
            meta[f"info_{key}"] = _flatten_tag_value(value)
    exif = getattr(img, "getexif", lambda: None)()
    if exif:
        for key, value in dict(exif).items():
            meta[f"exif_{key}"] = _flatten_tag_value(value)
    return meta


def _normalise_array(arr: np.ndarray) -> np.ndarray:
    """Pillow array output -> float32, keeping channel structure."""
    if arr.ndim == 2:
        out = arr.astype(np.float32)
    elif arr.ndim == 3:
        c = arr.shape[2]
        if c == 1:
            out = arr[:, :, 0].astype(np.float32)
        elif c in (2, 4):  # grey+alpha / RGBA -> drop alpha
            out = arr[:, :, :-1].mean(axis=2).astype(np.float32) if c == 2 else arr[:, :, :3].astype(np.float32)
        else:
            out = arr.astype(np.float32)
    else:
        raise ValueError(f"unsupported image array shape {arr.shape}")
    return np.clip(out, 0, None)


def load_image(source: str | os.PathLike[str] | bytes | bytearray | io.BytesIO, name: str | None = None) -> GelImage:
    """Read a gel image from a filesystem path, raw bytes or a file object."""
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        handle: Any = io.BytesIO(raw)
        default_name = "upload"
    else:
        raw = None
        handle = os.fspath(source) if isinstance(source, (str, os.PathLike)) else source
        if hasattr(handle, "seek"):
            handle.seek(0)
        default_name = os.path.basename(os.fspath(source)) if isinstance(source, (str, os.PathLike)) else "upload"

    with Image.open(handle) as img:
        metadata = _image_metadata(img)
        mode = img.mode
        n_frames = int(getattr(img, "n_frames", 1) or 1)
        frames: list[np.ndarray] = []
        dtype_name = "uint16"
        for i in range(n_frames):
            if i:
                img.seek(i)
            img.load()
            arr = np.array(img)
            dtype_name = np.dtype(arr.dtype).name
            frames.append(_normalise_array(arr))

    bit_depth = 8 if np.dtype(dtype_name) == np.uint8 else 16 if np.dtype(dtype_name).itemsize == 2 else 32

    if len(frames) > 1:
        # Pad to a common shape (some TIFF stacks carry differently sized pages).
        shapes = {f.shape for f in frames}
        if len(shapes) == 1:
            data = np.stack(frames, axis=0)
            is_stack = True
        else:
            data = frames[0]
            is_stack = False
    else:
        data = frames[0]
        is_stack = False

    return GelImage(
        data=np.asarray(data, dtype=np.float32),
        bit_depth=bit_depth,
        name=name or default_name,
        metadata=metadata,
        is_stack=is_stack,
        orig_dtype=dtype_name,
    )


def crop_image(image: GelImage, top: int, bottom: int, left: int, right: int) -> GelImage:
    """Return a cropped ``(y, x)`` copy of one plane of ``image``."""
    plane = image.view()
    h, w = plane.shape
    t = int(np.clip(top, 0, h - 1))
    b = int(np.clip(bottom, t + 1, h))
    l = int(np.clip(left, 0, w - 1))  # noqa: E741 - local name reads better
    r = int(np.clip(right, l + 1, w))
    out = image.copy_with(plane[t:b, l:r])
    return out
