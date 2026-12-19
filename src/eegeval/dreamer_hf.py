"""DREAMER as repackaged for the Monash MONSTER benchmark on Hugging Face.

This is not the official ``DREAMER.mat`` that ``data.load_dreamer`` reads. It
is a third-party copy (``monster-monash/DREAMERV`` and ``DREAMERA``, licence
"other") that the MONSTER authors made with the torcheeg toolkit:

  - ``DREAMERV_X.npy``         (170246, 14, 256) float32: 2 s windows at 128 Hz
  - ``DREAMERV_y.npy``         valence, 0 or 1 per window
  - ``DREAMERA_y.npy``         arousal, 0 or 1 per window
  - ``DREAMERV_metadata.npy``  a pickled dict holding ``subject_id`` per window

What the copy records and what had to be recovered:

  - Subject is recorded. The 23 subjects are stored one after another, 7402
    windows each.
  - Clip is not recorded. Windows are in clip order with a 64-sample stride
    (75% overlap), and every subject's label pair changes only at the same 17
    positions, which gives 18 segments of 67 to 394 s. ``WINDOWS_PER_CLIP``
    is that layout. The loader refuses a copy where a label changes inside a
    segment or where windows do not overlap sample for sample.
  - Ratings are not recorded, only a high/low label per target. The card says
    a rating of 3 or higher is high; this repo's own DREAMER loader uses
    above 3. The labels are used as shipped.
  - Presentation order is not recorded. ``order`` is file order.
  - Dominance, the ECG and the baseline recordings are not in the copy.

The overlapping windows are never passed on. Each clip is rebuilt as one
continuous signal, band-passed, cropped to its last ``tail_seconds`` and cut
into non-overlapping windows, the same steps ``data.dreamer_dataset`` applies
to the official file, so every clip gives the same number of trials.
"""
from __future__ import annotations

import io
import pickletools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DREAMER_CHANNELS, EEGDataset, tail_windows

HF_REPOS = "monster-monash/DREAMERV and monster-monash/DREAMERA"
SFREQ = 128.0
WINDOW = 256          # samples per stored window
STRIDE = 64           # samples between consecutive stored windows
# Stored windows per clip, in clip order, the same for every subject (sum 7402).
WINDOWS_PER_CLIP = [395, 259, 693, 329, 269, 377, 381, 785, 287, 131, 189, 359, 733, 337, 613, 387, 509, 369]
LABEL_FILES = {"valence": "DREAMERV_y.npy", "arousal": "DREAMERA_y.npy"}
X_FILE, META_FILE = "DREAMERV_X.npy", "DREAMERV_metadata.npy"
_ID_DTYPES = {"i1": np.int8, "u1": np.uint8}

LABEL_NOTE = (
    "high or low {target} as shipped in the Monash MONSTER copy of DREAMER on Hugging Face (1 is high). "
    "The 1 to 5 ratings are not in this copy, so the threshold is the copy's and was not re-derived: its "
    "card says 3 or higher is high, where this repo's DREAMER loader uses above 3. Clip identity is "
    "recovered from window order; presentation order is not recorded, so order is file order. "
    "Last {tail:g} s of each clip, rebuilt from the copy's overlapping windows and cut without overlap"
)


def read_subject_ids(path: str | Path) -> np.ndarray:
    """Read ``subject_id`` from the metadata file without unpickling it.

    The file is a pickled dict, and loading a pickle runs whatever code it
    names. This walks the pickle's opcodes instead and takes the byte string
    stored under the ``subject_id`` key, so nothing in the file is executed.
    """
    raw = Path(path).read_bytes()
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{path} is not a .npy file")
    header_bytes, offset = (2, 10) if raw[6] == 1 else (4, 12)
    body = raw[offset + int.from_bytes(raw[8:8 + header_bytes], "little"):]
    key_seen, dtype, payload = False, None, None
    try:
        for _op, arg, _ in pickletools.genops(io.BytesIO(body)):
            if isinstance(arg, str):
                key_seen = key_seen or arg == "subject_id"
                dtype = _ID_DTYPES.get(arg, dtype) if key_seen else dtype
            elif key_seen and payload is None and isinstance(arg, (bytes, bytearray)) and len(arg) > 1:
                payload = bytes(arg)
    except Exception as exc:                      # a truncated or non-pickle body
        raise ValueError(f"{path}: could not read a subject_id array ({exc})") from exc
    if payload is None or dtype is None:
        raise ValueError(f"{path}: no one-byte integer subject_id array found")
    return np.frombuffer(payload, dtype=dtype)


def load_dreamer_hf(
    root: str | Path = "data/dreamer_hf",
    target: str = "valence",
    subjects: list[int] | None = None,
    tail_seconds: float = 60.0,
    window_seconds: float = 4.0,
    step_seconds: float = 4.0,
    l_freq: float | None = 1.0,
    h_freq: float | None = 45.0,
    layout: Sequence[int] = WINDOWS_PER_CLIP,
) -> EEGDataset:
    """Load the Monash copy of DREAMER into an ``EEGDataset``.

    ``layout`` is the number of stored windows per clip. The default is the
    published copy's; tests pass a smaller one for a smaller fixture.
    """
    if target not in LABEL_FILES:
        raise ValueError(f"target must be valence or arousal (the copy has no other labels), got '{target}'")
    root = Path(root)
    missing = [f for f in (X_FILE, META_FILE, *LABEL_FILES.values()) if not (root / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{missing} not found under {root}. This loader reads the Hugging Face datasets {HF_REPOS} "
            f"(about 2.4 GB): the X, y and metadata files of DREAMERV plus DREAMERA_y.npy."
        )
    X = np.load(root / X_FILE, mmap_mode="r", allow_pickle=False)
    labels = {t: np.load(root / f, allow_pickle=False) for t, f in LABEL_FILES.items()}
    ids = read_subject_ids(root / META_FILE)
    bounds = np.r_[0, np.cumsum(layout)]
    starts = _subject_starts(ids, X, labels, int(bounds[-1]))
    if subjects is not None:
        absent = sorted(set(subjects) - set(starts))
        if absent:
            raise ValueError(f"subjects {absent} are not in this copy (it has {sorted(starts)})")
        starts = {s: starts[s] for s in sorted(subjects)}

    cut = dict(tail_seconds=tail_seconds, window_seconds=window_seconds, step_seconds=step_seconds,
               l_freq=l_freq, h_freq=h_freq)
    Xs, ys, rows = [], [], []
    for subj, first in starts.items():
        for clip in range(len(layout)):
            lo, hi = first + int(bounds[clip]), first + int(bounds[clip + 1])
            for name, y in labels.items():
                if len(np.unique(y[lo:hi])) != 1:
                    raise ValueError(
                        f"subject {subj}: the {name} label changes inside clip {clip} (windows {lo} to {hi - 1}), "
                        f"so this copy does not have the expected clip layout"
                    )
            sig = _rebuild(np.asarray(X[lo:hi]), subj, clip)
            for x in tail_windows(sig, SFREQ, f"subject {subj} clip {clip}", **cut):
                Xs.append(x)
                ys.append(int(labels[target][lo]))
                rows.append(dict(subject=int(subj), session=0, block=clip, order=len(rows), stimulus=clip))

    ch_names = DREAMER_CHANNELS if X.shape[1] == len(DREAMER_CHANNELS) else [f"EEG{i:02d}" for i in range(X.shape[1])]
    return EEGDataset(
        X=np.stack(Xs), y=np.asarray(ys, dtype=int), meta=pd.DataFrame(rows), sfreq=SFREQ,
        ch_names=list(ch_names), class_names=[f"low_{target}", f"high_{target}"],
        name=f"dreamer_hf_{target}", label_note=LABEL_NOTE.format(target=target, tail=tail_seconds),
    )


def _subject_starts(ids: np.ndarray, X: np.ndarray, labels: dict[str, np.ndarray], per_subject: int) -> dict[int, int]:
    """First window of each subject, after checking the files agree with each other and the layout."""
    if X.ndim != 3 or X.shape[2] != WINDOW:
        raise ValueError(f"expected windows of {WINDOW} samples, got an array of shape {X.shape}")
    for name, y in labels.items():
        if len(y) != len(X) or not np.isin(y, (0, 1)).all():
            raise ValueError(
                f"{name} labels: expected {len(X)} values of 0 or 1, got {len(y)} values {np.unique(y)[:5]}")
    if len(ids) != len(X):
        raise ValueError(f"{len(ids)} subject ids for {len(X)} windows")
    edges = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1, len(ids)]
    starts: dict[int, int] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        subj = int(ids[lo])
        if subj in starts:
            raise ValueError(f"subject {subj} appears in more than one stretch of the file")
        if hi - lo != per_subject:
            raise ValueError(f"{hi - lo} windows for subject {subj}, expected {per_subject}")
        starts[subj] = int(lo)
    return starts


def _rebuild(windows: np.ndarray, subj: int, clip: int) -> np.ndarray:
    """One continuous clip from its overlapping windows, after checking they really overlap.

    Consecutive windows must share all but ``STRIDE`` samples exactly. Then
    every ``WINDOW // STRIDE``-th window tiles the clip without overlap, and
    the last window supplies the samples after the final whole tile.
    """
    keep = WINDOW - STRIDE
    if not np.array_equal(windows[1:, :, :keep], windows[:-1, :, STRIDE:]):
        raise ValueError(
            f"subject {subj} clip {clip}: consecutive windows do not overlap by {keep} samples, "
            f"so the clip cannot be rebuilt on a {STRIDE}-sample stride"
        )
    every = WINDOW // STRIDE
    tiles = [windows[i] for i in range(0, len(windows), every)]
    left = ((len(windows) - 1) % every) * STRIDE
    if left:
        tiles.append(windows[-1][:, -left:])
    return np.concatenate(tiles, axis=-1).astype(np.float64)
