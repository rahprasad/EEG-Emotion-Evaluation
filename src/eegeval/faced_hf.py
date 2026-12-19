"""FACED as repackaged by braindecode on Hugging Face (``braindecode/faced``).

This is not the official preprocessed release that ``data.load_faced`` was
written for. It is a third-party copy built from the raw recordings:

  - 123 subjects, 26 of the 32 channels, resampled to 200 Hz, high-pass 0.1 Hz,
    scaled to microvolts. No artifact rejection, no ICA.
  - Already cut into 10 s windows over the whole of each clip.
  - 24 of FACED's 28 clips. The four neutral clips are not in it, so there are
    8 emotions (3 clips each) or 2 valence classes (12 clips each), not 9 and 3.
  - One row of metadata per window: the clip (``video_index``), its target
    emotion, and that person's own ratings of the clip.

Layout read here::

    <root>/sourcedata/braindecode/dataset.zarr/recording_<i>/zarr.json     subject, sfreq, channels
    <root>/sourcedata/braindecode/dataset.zarr/recording_<i>/data          (windows, channels, samples)
    <root>/sourcedata/braindecode/dataset.zarr/recording_<i>/metadata.tsv  one row per window

Clips differ in length (30 to 120 s). The matched stimulus-holdout pair needs
the same number of trials per clip, so the loader keeps the last
``tail_seconds`` of every clip, which is also what the official preprocessed
release does (it keeps the last 30 s).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import EEGDataset, tail_windows

HF_REPO = "braindecode/faced"
STORE = Path("sourcedata") / "braindecode" / "dataset.zarr"

# Order of the copy's own ``target`` codes with the absent neutral (4) removed.
FACED_HF_EMOTIONS = [
    "anger", "disgust", "fear", "sadness",
    "amusement", "inspiration", "joy", "tenderness",
]
VALENCE = ["negative", "positive"]

LABEL_NOTE = (
    "the clip's target {what}, the same for everyone who watched it. FACED as repackaged by "
    "braindecode on Hugging Face: 24 of the 28 clips (the 4 neutral clips are not in this copy), "
    "26 channels at 200 Hz, last {tail:g} s of each clip, no artifact rejection"
)


def load_faced_hf(
    root: str | Path = "data/faced_hf",
    subjects: list[int] | None = None,
    coarse_valence: bool = False,
    tail_seconds: float = 30.0,
    window_seconds: float = 4.0,
    step_seconds: float = 4.0,
    l_freq: float | None = 1.0,
    h_freq: float | None = 45.0,
) -> EEGDataset:
    """Load the braindecode copy of FACED into an ``EEGDataset``.

    Per clip viewing: join that clip's consecutive 10 s windows back into one
    signal, band-pass the whole of it, keep the last ``tail_seconds``, and cut
    windows. Filtering before cropping keeps the filter's start-up out of the
    tail (``data.tail_windows``, the same code the DREAMER loaders use).
    A clip viewing is one ``block``; ``stimulus`` is the clip's
    ``video_index``, shared by everyone; ``order`` follows each person's own
    presentation order, which the copy preserves.
    """
    import zarr

    by_subject: dict[int, Path] = {}
    for rec in _recordings(Path(root)):
        subj = int(zarr.open_group(str(rec), mode="r").attrs["description"]["subject"])
        if subj in by_subject:
            raise ValueError(f"subject {subj} has more than one recording ({by_subject[subj].name} and {rec.name})")
        by_subject[subj] = rec
    if subjects is not None:
        missing = sorted(set(subjects) - set(by_subject))
        if missing:
            raise ValueError(f"subjects {missing} are not in the store (it has {min(by_subject)} to {max(by_subject)})")
        by_subject = {s: by_subject[s] for s in subjects}

    cut = dict(tail_seconds=tail_seconds, window_seconds=window_seconds, step_seconds=step_seconds,
               l_freq=l_freq, h_freq=h_freq)
    Xs, ys, rows = [], [], []
    sfreq, ch_names = 0.0, []
    clip_emotion: dict[int, str] = {}
    clip_valence: dict[int, str] = {}
    for subj in sorted(by_subject):
        rec = by_subject[subj]
        group = zarr.open_group(str(rec), mode="r")
        info = group.attrs["info"]
        this_sfreq, this_chs = float(info["sfreq"]), [c["ch_name"] for c in info["chs"]]
        if ch_names and (this_chs != ch_names or this_sfreq != sfreq):
            raise ValueError(f"subject {subj}: channels or sampling rate differ from the earlier recordings")
        sfreq, ch_names = this_sfreq, this_chs
        data = np.asarray(group["data"][:], dtype=np.float32)
        meta = pd.read_csv(rec / "metadata.tsv", sep="\t", index_col=0)
        # Row k of the table must describe window k of the array; nothing else ties them together.
        if not meta.index.equals(pd.RangeIndex(len(data))):
            raise ValueError(
                f"subject {subj}: metadata rows do not line up with the {len(data)} windows "
                f"(expected row labels 0 to {len(data) - 1} in order)"
            )
        widths = (meta["i_stop_in_trial"] - meta["i_start_in_trial"]).unique()
        if widths.tolist() != [data.shape[-1]]:
            raise ValueError(
                f"subject {subj}: windows are {sorted(widths.tolist())} samples in the metadata "
                f"and {data.shape[-1]} in the array"
            )

        # presentation order is where the clip sits in the recording, not where its rows sit in the table
        clips = sorted(meta.groupby("video_index", sort=False), key=lambda item: item[1]["i_start_in_trial"].min())
        for video, clip in clips:
            emotion = _one_value(clip["emotion_label"], subj, video).lower()
            valence = _one_value(clip["binary_label"], subj, video).lower()
            _same_for_everyone(clip_emotion, int(video), emotion, subj)
            _same_for_everyone(clip_valence, int(video), valence, subj)
            sig = _join(data, clip, subj, video)
            for x in tail_windows(sig, sfreq, f"subject {subj} clip {video}", **cut):
                Xs.append(x)
                ys.append(_label(emotion, valence, coarse_valence))
                rows.append(dict(subject=subj, session=0, block=int(video), order=len(rows), stimulus=int(video),
                                 valence_rating=float(clip["Valence"].iloc[0]),
                                 arousal_rating=float(clip["Arousal"].iloc[0])))

    what = "valence" if coarse_valence else "emotion"
    return EEGDataset(
        X=np.stack(Xs), y=np.asarray(ys, dtype=int), meta=pd.DataFrame(rows), sfreq=sfreq,
        ch_names=ch_names, class_names=VALENCE if coarse_valence else FACED_HF_EMOTIONS,
        name="faced_hf_valence" if coarse_valence else "faced_hf",
        label_note=LABEL_NOTE.format(what=what, tail=tail_seconds),
    )


def _recordings(root: Path) -> list[Path]:
    store = root / STORE
    recordings = sorted(store.glob("recording_*"), key=lambda p: int(p.name.split("_")[1]))
    if not recordings:
        raise FileNotFoundError(
            f"No recordings under {store}. This loader reads the Hugging Face dataset "
            f"'{HF_REPO}' (about 4.7 GB); download it to {root} first."
        )
    return recordings


def _one_value(column: pd.Series, subj: int, video) -> str:
    values = column.unique()
    if len(values) != 1:
        raise ValueError(f"subject {subj} clip {video}: {column.name} takes {len(values)} values within one clip")
    return str(values[0])


def _same_for_everyone(seen: dict[int, str], video: int, value: str, subj: int) -> None:
    """A clip's label is a property of the clip. Refuse a copy where it varies by person."""
    if seen.setdefault(video, value) != value:
        raise ValueError(f"clip {video} is '{seen[video]}' for one subject and '{value}' for subject {subj}")


def _join(data: np.ndarray, clip: pd.DataFrame, subj: int, video) -> np.ndarray:
    """Concatenate one clip's windows in time. They must be consecutive and gap-free."""
    clip = clip.sort_values("i_start_in_trial")
    starts = clip["i_start_in_trial"].to_numpy()
    stops = clip["i_stop_in_trial"].to_numpy()
    if not np.array_equal(starts[1:], stops[:-1]):
        raise ValueError(f"subject {subj} clip {video}: windows are not contiguous, so they cannot be rejoined")
    return np.concatenate([data[i] for i in clip.index.to_numpy()], axis=-1).astype(np.float64)


def _label(emotion: str, binary: str, coarse_valence: bool) -> int:
    if coarse_valence:
        if binary not in VALENCE:
            raise ValueError(f"unexpected valence label '{binary}' (this copy should hold only {VALENCE})")
        return VALENCE.index(binary)
    if emotion not in FACED_HF_EMOTIONS:
        raise ValueError(f"unexpected emotion '{emotion}' (this copy should hold only {FACED_HF_EMOTIONS})")
    return FACED_HF_EMOTIONS.index(emotion)
