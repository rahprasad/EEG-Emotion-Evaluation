"""Dataset loaders.

Everything downstream consumes an ``EEGDataset``: a (trials, channels, samples)
array plus per-trial metadata. The metadata is what makes honest evaluation
possible — you cannot build a leave-one-subject-out split, or guard against
temporal leakage, without knowing which subject / session / block each trial
came from.

Loaders in this module:
  - ``load_synthetic``    : no download. Planted subject, block and (optionally)
                            stimulus structure, so every leak has a known size.
  - ``load_physionet_mi`` : PhysioNet EEG Motor Movement/Imagery, 109 subjects.
                            MNE downloads it, no registration. Motor imagery,
                            not emotion: the negative control.
  - ``load_faced``        : the official preprocessed FACED release (Synapse
                            account). Written to the documented layout, not yet
                            run on the real files.
  - ``load_dreamer``      : the official ``DREAMER.mat`` (by request to the
                            authors). Tested on fixtures in that layout only.

The emotion results in the README come from ``faced_hf`` and ``dreamer_hf``
(third-party Hugging Face copies) and ``dreamer_sim`` (a simulation on
DREAMER's design). All of them cut clips into trials with ``tail_windows``.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


@dataclass
class EEGDataset:
    """Trials + the metadata that honest splitting depends on.

    X     : float32 (n_trials, n_channels, n_samples)
    y     : int     (n_trials,) class labels, 0..n_classes-1
    meta  : DataFrame with at least columns
              subject : int   — who
              session : int   — recording session (drift boundary)
              block   : int   — contiguous stimulus block within a session
                                (e.g. one video clip). Trials inside a block
                                are NOT independent samples.
              order   : int   — global acquisition order (for temporal holdout)
            and optionally
              stimulus: int   — which stimulus (film clip) was shown, with the
                                same id for every subject who saw it. Needed
                                for the joint subject + stimulus holdout.
    sfreq : sampling rate in Hz
    ch_names : channel names
    class_names : label -> name
    """

    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    sfreq: float
    ch_names: list[str]
    class_names: list[str]
    name: str = "dataset"
    label_note: str = ""      # how labels were derived, e.g. the rating threshold

    def __post_init__(self) -> None:
        if self.X.ndim != 3 or not len(self.X) == len(self.y) == len(self.meta):
            raise ValueError("X must be (trials, channels, samples), with one label and one meta row per trial")
        missing = {"subject", "session", "block", "order"} - set(self.meta.columns)
        if missing:
            raise ValueError(f"meta is missing {sorted(missing)}")
        self.meta = self.meta.reset_index(drop=True)

    @property
    def n_trials(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[2])

    @property
    def subjects(self) -> np.ndarray:
        return np.unique(self.meta["subject"].to_numpy())

    @property
    def has_stimulus(self) -> bool:
        return "stimulus" in self.meta.columns

    def subset(self, idx: np.ndarray) -> EEGDataset:
        return EEGDataset(
            X=self.X[idx],
            y=self.y[idx],
            meta=self.meta.iloc[idx].reset_index(drop=True),
            sfreq=self.sfreq,
            ch_names=self.ch_names,
            class_names=self.class_names,
            name=self.name,
            label_note=self.label_note,
        )

    def summary(self) -> str:
        return (
            f"{self.name}: {self.n_trials} trials, {self.n_channels} ch, "
            f"{self.n_samples} samples @ {self.sfreq:g} Hz, "
            f"{len(self.subjects)} subjects, {len(self.class_names)} classes"
        )


def parse_subjects(spec: str | None) -> list[int] | None:
    """``"1-20"`` or ``"1,2,3"`` from the command line; nothing means the loader's default."""
    if not spec:
        return None
    if "-" in spec:
        first, last = spec.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(x) for x in spec.split(",")]


def bandpass_sos(l_freq: float | None, h_freq: float | None, sfreq: float) -> np.ndarray | None:
    """4th-order Butterworth as second-order sections; ``None`` when both edges are off."""
    nyq = sfreq / 2.0
    if l_freq and h_freq:
        return butter(4, [l_freq / nyq, min(h_freq, 0.95 * nyq) / nyq], btype="band", output="sos")
    if l_freq:
        return butter(4, l_freq / nyq, btype="high", output="sos")
    if h_freq:
        return butter(4, min(h_freq, 0.95 * nyq) / nyq, btype="low", output="sos")
    return None


def tail_windows(sig: np.ndarray, sfreq: float, who: str, *, tail_seconds: float, window_seconds: float,
                 step_seconds: float, l_freq: float | None, h_freq: float | None) -> np.ndarray:
    """One clip, (channels, samples) -> float32 (windows, channels, window samples).

    Band-pass the whole clip, keep its last ``tail_seconds``, cut windows.
    Filtering before cropping keeps the filter's start-up out of the tail (its
    end transient does fall in the last window). Every emotion loader cuts
    trials here, so the real files, the copies and the simulation share one path.
    """
    win, step, tail = (int(round(v * sfreq)) for v in (window_seconds, step_seconds, tail_seconds))
    if tail < win:
        raise ValueError(f"tail_seconds={tail_seconds:g} is shorter than one window of {window_seconds:g} s")
    if sig.shape[1] < tail:
        raise ValueError(f"{who} has {sig.shape[1] / sfreq:.0f} s, shorter than tail_seconds={tail_seconds:g}")
    sos = bandpass_sos(l_freq, h_freq, sfreq)
    if sos is not None:
        sig = sosfiltfilt(sos, sig, axis=-1)
    sig = sig[:, -tail:]
    return np.stack([sig[:, start:start + win] for start in range(0, tail - win + 1, step)]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Synthetic
# --------------------------------------------------------------------------- #

def load_synthetic(
    n_subjects: int = 12,
    n_sessions: int = 2,
    n_blocks_per_session: int = 4,
    trials_per_block: int = 8,
    n_channels: int = 16,
    sfreq: float = 128.0,
    trial_seconds: float = 2.0,
    n_classes: int = 3,
    class_snr: float = 0.35,
    subject_warp: float = 1.1,
    subject_gain: float = 0.6,
    subject_rhythm: float = 0.5,
    block_gain: float = 0.35,
    n_stimuli: int = 0,
    stimulus_snr: float = 0.35,
    seed: int = 0,
) -> EEGDataset:
    """Synthetic EEG with the failure structure of the real thing.

    The class signal is a weak *spatial* pattern on a shared 10 Hz rhythm,
    warped by a subject-specific mixing matrix (same process, different head).
    Subject identity shows up the way it does in real EEG — as per-channel
    gain and an idle rhythm with its own topography and frequency — and each
    block carries its own gain (arousal / impedance drift). None of these are
    DC offsets, so they survive band-pass filtering and shape covariance,
    which is exactly what lets a leaky split memorise them.

    With defaults: naive_trial >> within_subject > loso. Set ``subject_warp``
    and ``subject_gain`` toward 0 to make LOSO easy; raise ``block_gain`` to
    make the naive split leak harder.

    ``n_stimuli > 0`` switches to a shared-stimulus design (name
    ``synthetic_stim``): every subject sees the same ``n_stimuli`` clips once
    each, in their own random order, one clip per block, and a clip has one
    class for everyone. Each clip also leaves its own signature in the EEG, a
    fixed topography on an 18 Hz rhythm that is the same for every subject,
    the way a film's cuts and soundtrack drive sensory cortex regardless of
    how it makes anyone feel. A model can then score well on a new person by
    recognising the clip, which is what the joint subject + stimulus holdout
    removes. ``n_blocks_per_session`` is ignored in this mode. With
    ``n_stimuli=0`` nothing below draws from the generator, so the default
    dataset is bit-identical to what it was before the option existed.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(sfreq * trial_seconds)
    t = np.linspace(0, trial_seconds, n_samples, endpoint=False)
    rhythm = np.sin(2 * np.pi * 10.0 * t)

    class_topo = rng.normal(size=(n_classes, n_channels))
    class_topo /= np.linalg.norm(class_topo, axis=1, keepdims=True)

    if n_stimuli:
        return _synthetic_shared_stimuli(
            rng, t, rhythm, class_topo, n_subjects=n_subjects, n_sessions=n_sessions,
            trials_per_block=trials_per_block, n_channels=n_channels, sfreq=sfreq,
            n_classes=n_classes, class_snr=class_snr, subject_warp=subject_warp,
            subject_gain=subject_gain, subject_rhythm=subject_rhythm, block_gain=block_gain,
            n_stimuli=n_stimuli, stimulus_snr=stimulus_snr,
        )

    Xs, ys, rows = [], [], []
    order = 0
    for s in range(n_subjects):
        warped, gain_s, idle_topo, idle = _subject_profile(
            rng, class_topo, t, n_channels=n_channels, subject_warp=subject_warp, subject_gain=subject_gain)
        for sess in range(n_sessions):
            for b in range(n_blocks_per_session):
                label = int(rng.integers(n_classes))
                gain_b = np.exp(block_gain * rng.normal(size=n_channels))
                block_id = sess * n_blocks_per_session + b
                for _ in range(trials_per_block):
                    noise = rng.normal(size=(n_channels, n_samples))
                    noise = np.cumsum(noise, axis=1) / np.sqrt(np.arange(1, n_samples + 1))  # 1/f-ish
                    sig = (
                        noise * (gain_s * gain_b)[:, None]
                        + subject_rhythm * idle_topo[:, None] * idle[None, :]
                        + class_snr * warped[label][:, None] * rhythm[None, :]
                    )
                    Xs.append(sig.astype(np.float32))
                    ys.append(label)
                    rows.append(dict(subject=s, session=sess, block=block_id, order=order))
                    order += 1

    return EEGDataset(
        X=np.stack(Xs), y=np.asarray(ys, dtype=int), meta=pd.DataFrame(rows), sfreq=sfreq,
        ch_names=[f"C{i:02d}" for i in range(n_channels)],
        class_names=[f"class_{k}" for k in range(n_classes)],
        name="synthetic",
    )


def _subject_profile(rng: np.random.Generator, class_topo: np.ndarray, t: np.ndarray, *, n_channels: int,
                     subject_warp: float, subject_gain: float) -> tuple[np.ndarray, ...]:
    """One synthetic head: warped class topographies, channel gains, idle rhythm."""
    R = np.eye(n_channels) + subject_warp * rng.normal(size=(n_channels, n_channels)) / np.sqrt(n_channels)
    warped = class_topo @ R.T
    warped /= np.linalg.norm(warped, axis=1, keepdims=True)
    gain = np.exp(subject_gain * rng.normal(size=n_channels))
    idle_topo = rng.normal(size=n_channels)
    idle_topo /= np.linalg.norm(idle_topo)
    idle = np.sin(2 * np.pi * rng.uniform(7.5, 12.5) * t + rng.uniform(0, 2 * np.pi))
    return warped, gain, idle_topo, idle


def _synthetic_shared_stimuli(
    rng, t, rhythm, class_topo, *, n_subjects, n_sessions, trials_per_block, n_channels,
    sfreq, n_classes, class_snr, subject_warp, subject_gain, subject_rhythm, block_gain,
    n_stimuli, stimulus_snr,
) -> EEGDataset:
    if n_stimuli < 2 * n_classes:
        raise ValueError(
            f"n_stimuli={n_stimuli} is too few: a stimulus holdout needs at least two "
            f"clips per class ({2 * n_classes}) so train still covers every class"
        )
    n_samples = len(t)
    stim_class = np.arange(n_stimuli) % n_classes
    stim_topo = rng.normal(size=(n_stimuli, n_channels))
    stim_topo /= np.linalg.norm(stim_topo, axis=1, keepdims=True)
    stim_rhythm = np.sin(2 * np.pi * 18.0 * t)
    per_session = int(np.ceil(n_stimuli / n_sessions))
    scale = 1.0 / np.sqrt(np.arange(1, n_samples + 1))

    Xs, ys, rows = [], [], []
    order = 0
    for s in range(n_subjects):
        warped, gain_s, idle_topo, idle = _subject_profile(
            rng, class_topo, t, n_channels=n_channels, subject_warp=subject_warp, subject_gain=subject_gain)
        for position, stim in enumerate(rng.permutation(n_stimuli)):
            label = int(stim_class[stim])
            gain_b = np.exp(block_gain * rng.normal(size=n_channels))
            for _ in range(trials_per_block):
                noise = np.cumsum(rng.normal(size=(n_channels, n_samples)), axis=1) * scale
                sig = (
                    noise * (gain_s * gain_b)[:, None]
                    + subject_rhythm * idle_topo[:, None] * idle[None, :]
                    + class_snr * warped[label][:, None] * rhythm[None, :]
                    + stimulus_snr * stim_topo[stim][:, None] * stim_rhythm[None, :]
                )
                Xs.append(sig.astype(np.float32))
                ys.append(label)
                rows.append(dict(subject=s, session=position // per_session, block=position,
                                 order=order, stimulus=int(stim)))
                order += 1

    return EEGDataset(
        X=np.stack(Xs), y=np.asarray(ys, dtype=int), meta=pd.DataFrame(rows), sfreq=sfreq,
        ch_names=[f"C{i:02d}" for i in range(n_channels)],
        class_names=[f"class_{k}" for k in range(n_classes)],
        name="synthetic_stim",
        label_note="one class per stimulus, assigned by construction",
    )


# --------------------------------------------------------------------------- #
# PhysioNet EEG Motor Movement / Imagery (no registration)
# --------------------------------------------------------------------------- #

def load_physionet_mi(
    subjects: list[int] | None = None,
    runs: tuple[int, ...] = (4, 8, 12),   # motor imagery: left vs right hand
    tmin: float = 0.5,
    tmax: float = 2.5,
    l_freq: float = 4.0,
    h_freq: float = 40.0,
    resample: float | None = 128.0,
    path: str | Path = "data/physionet",
    verbose: bool = False,
) -> EEGDataset:
    """PhysioNet EEGMMIDB via ``mne.datasets.eegbci``.

    ``path`` is passed explicitly so MNE never prompts to write a config
    entry; the download lands under ``<path>/MNE-eegbci``.

    Runs 4/8/12 are imagined left vs right hand; each run is treated as one
    ``block`` and each subject has one ``session``. All 109 subjects by default
    (about 330 files, downloaded on first use).
    """
    import mne
    from mne.datasets import eegbci
    from mne.io import read_raw_edf

    if subjects is None:
        subjects = list(range(1, 110))

    event_id = dict(T1=0, T2=1)   # T1 = left, T2 = right (in these runs)
    Xs, ys, rows = [], [], []
    order = 0
    ch_names: list[str] = []
    sfreq_out: float = 0.0

    for s in subjects:
        paths = eegbci.load_data(s, runs, path=str(path), update_path=False, verbose=verbose)
        for run_idx, p in zip(runs, paths):
            raw = read_raw_edf(p, preload=True, verbose=verbose)
            eegbci.standardize(raw)
            raw.set_montage("standard_1005", on_missing="ignore")
            raw.filter(l_freq, h_freq, fir_design="firwin", verbose=verbose)
            if resample:
                raw.resample(resample, verbose=verbose)
            events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=verbose)
            picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
            epochs = mne.Epochs(
                raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                picks=picks, baseline=None, preload=True, verbose=verbose,
            )
            X = epochs.get_data(copy=True).astype(np.float32)
            y = epochs.events[:, -1]
            if not ch_names:
                ch_names = epochs.ch_names
                sfreq_out = float(epochs.info["sfreq"])
            for i in range(len(y)):
                Xs.append(X[i])
                ys.append(int(y[i]))
                rows.append(dict(subject=s, session=0, block=run_idx, order=order))
                order += 1

    # trim to equal length in case of off-by-one from resampling
    n_min = min(x.shape[1] for x in Xs)
    X = np.stack([x[:, :n_min] for x in Xs])
    return EEGDataset(
        X=X, y=np.asarray(ys), meta=pd.DataFrame(rows), sfreq=sfreq_out,
        ch_names=ch_names, class_names=["left_hand", "right_hand"],
        name="physionet_mi",
    )


# --------------------------------------------------------------------------- #
# FACED  (requires Synapse account; preprocessed release)
# --------------------------------------------------------------------------- #

FACED_EMOTIONS = [
    "anger", "disgust", "fear", "sadness", "neutral",
    "amusement", "inspiration", "joy", "tenderness",
]


def load_faced(
    root: str | Path,
    subjects: list[int] | None = None,
    window_seconds: float = 4.0,
    step_seconds: float = 4.0,
    coarse_valence: bool = False,
) -> EEGDataset:
    """FACED: Finer-grained Affective Computing EEG Dataset.

    Expected layout of the preprocessed release (one file per subject)::

        <root>/sub000.pkl ... sub122.pkl

    Each pickle holds an array of shape (28 clips, 32 ch, T samples) at 250 Hz
    (clip durations vary in the raw release; the preprocessed release crops
    to a fixed length). Clip -> emotion mapping is the published 28-clip
    order: 3 clips per emotion for the 8 non-neutral emotions and 4 neutral
    clips. Adjust ``FACED_CLIP_LABELS`` below if your release documents a
    different order.

    Windows are cut within each clip; a clip is one ``block``. This is the
    detail that matters: windows from the same clip share label AND share
    slow drift, so a random trial split leaks across them.

    ``order`` is the clip index, which assumes clips were presented in the
    array order. If the release documents per-subject randomised
    presentation, ``order`` must come from that metadata instead, or the
    within-subject protocol is not temporal.

    ``coarse_valence=True`` collapses to {negative, neutral, positive}, which
    is the common 3-class benchmark and more learnable cross-subject.
    """
    import pickle

    root = Path(root)
    files = sorted(root.glob("sub*.pkl"))
    if not files:
        raise FileNotFoundError(
            f"No sub*.pkl under {root}. Request FACED at Synapse, download the "
            "preprocessed release, and point --faced-root at the folder."
        )
    if subjects is not None:
        files = [f for f in files if int(f.stem[3:]) in subjects]

    sfreq = 250.0
    win = int(window_seconds * sfreq)
    step = int(step_seconds * sfreq)

    Xs, ys, rows = [], [], []
    order = 0
    for f in files:
        subj = int(f.stem[3:])
        with open(f, "rb") as fh:
            arr = pickle.load(fh)   # (28, 32, T)
        arr = np.asarray(arr, dtype=np.float32)
        for clip in range(arr.shape[0]):
            label = FACED_CLIP_LABELS[clip]
            if coarse_valence:
                label = _to_valence(label)
            T = arr.shape[2]
            for start in range(0, T - win + 1, step):
                Xs.append(arr[clip, :, start:start + win])
                ys.append(int(label))
                rows.append(dict(subject=subj, session=0, block=clip, order=order))
                order += 1

    names = ["negative", "neutral", "positive"] if coarse_valence else FACED_EMOTIONS
    return EEGDataset(
        X=np.stack(Xs), y=np.asarray(ys), meta=pd.DataFrame(rows), sfreq=sfreq,
        ch_names=[f"EEG{i:02d}" for i in range(32)], class_names=names,
        name="faced_valence" if coarse_valence else "faced",
    )


# Clip order of the processed release as used by the FACED reference code:
# the four negative emotions, then the four neutral clips, then the four
# positive emotions. Verify against the dataset README before trusting
# cross-clip results; if the order differs, only this list changes.
FACED_CLIP_LABELS: list[int] = (
    [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3          # anger, disgust, fear, sadness
    + [4] * 4                                      # neutral
    + [5] * 3 + [6] * 3 + [7] * 3 + [8] * 3        # amusement, inspiration, joy, tenderness
)


def _to_valence(label: int) -> int:
    if label in (0, 1, 2, 3):
        return 0   # negative
    if label == 4:
        return 1   # neutral
    return 2       # positive


# --------------------------------------------------------------------------- #
# DREAMER  (access by request to the authors; single .mat file)
# --------------------------------------------------------------------------- #

# Emotiv EPOC electrode order as stored in DREAMER.EEG_Electrodes.
DREAMER_CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
]
DREAMER_TARGETS = {"valence": "ScoreValence", "arousal": "ScoreArousal", "dominance": "ScoreDominance"}


@dataclass(frozen=True)
class DreamerSubject:
    """One subject as DREAMER stores them: a recording and a rating per clip.

    stimuli : one array per clip, (samples, n_channels), the orientation in the file
    scores  : target name ("valence", ...) -> (n_clips,) self-ratings, 1..5
    """

    stimuli: tuple
    scores: dict


def load_dreamer(
    path: str | Path = "data/dreamer/DREAMER.mat",
    target: str = "valence",
    threshold: float = 3.0,
    subjects: list[int] | None = None,
    tail_seconds: float = 60.0,
    window_seconds: float = 4.0,
    step_seconds: float = 4.0,
    l_freq: float | None = 1.0,
    h_freq: float | None = 45.0,
) -> EEGDataset:
    """DREAMER: 23 subjects, 18 film clips, 14-channel Emotiv EPOC at 128 Hz.

    Expected layout (the published ``DREAMER.mat``)::

        DREAMER.EEG_SamplingRate                 128
        DREAMER.EEG_Electrodes                   14 names
        DREAMER.Data{s}.EEG.stimuli{c}           (samples, 14) for clip c
        DREAMER.Data{s}.EEG.baseline{c}          (samples, 14), unused here
        DREAMER.Data{s}.ScoreValence(c)          self-rating 1..5
        DREAMER.Data{s}.ScoreArousal(c)
        DREAMER.Data{s}.ScoreDominance(c)

    Written against that layout and tested against files built to it (a small
    fixture, and the simulated recording in ``dreamer_sim``). It has not been
    run on the real file.

    Labels are each subject's own rating of each clip, binarised as
    ``score > threshold``. That choice moves the class balance a lot (ratings
    of exactly 3 are common), so the threshold is a parameter, it is recorded
    in ``label_note``, and the raw rating is kept in ``meta['score']``.
    Report the class balance next to any accuracy from this loader.

    Clips run 65 to 393 s. Only the last ``tail_seconds`` of each is used,
    cut into windows; a clip is one ``block`` and one ``stimulus``. Windows
    from one clip share a label, a rating and slow drift, so a random trial
    split leaks across them. Because every subject watched the same 18 clips,
    plain leave-one-subject-out still tests on clips the model trained on.
    The ``loso_stimulus`` protocol holds those out as well.

    ``order`` follows the clip index in the file. If clips were presented in
    a different order per subject, ``order`` is not acquisition order and the
    within-subject protocol is not temporal. Not yet verified.

    Subjects are numbered 1..23 in file order.
    """
    import scipy.io

    if target not in DREAMER_TARGETS:
        raise ValueError(f"target must be one of {sorted(DREAMER_TARGETS)}, got '{target}'")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. DREAMER is released on request (Zenodo record "
            "546113, Katsigiannis and Ramzan). Put DREAMER.mat at this path."
        )

    root = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)["DREAMER"]
    records = np.atleast_1d(root.Data)
    wanted = list(range(1, len(records) + 1)) if subjects is None else list(subjects)
    unknown = [s for s in wanted if not 1 <= s <= len(records)]
    if unknown or not wanted:
        raise ValueError(
            f"no such subjects {unknown}: file has subjects 1..{len(records)}, asked for {subjects}"
        )

    def from_file():
        for subj in wanted:
            rec = records[subj - 1]
            scores = np.atleast_1d(getattr(rec, DREAMER_TARGETS[target])).astype(float)
            yield subj, DreamerSubject(stimuli=tuple(np.atleast_1d(rec.EEG.stimuli)), scores={target: scores})

    return dreamer_dataset(
        from_file(), sfreq=float(root.EEG_SamplingRate),
        ch_names=[str(c) for c in np.atleast_1d(root.EEG_Electrodes)],
        target=target, threshold=threshold, tail_seconds=tail_seconds, window_seconds=window_seconds,
        step_seconds=step_seconds, l_freq=l_freq, h_freq=h_freq, name=f"dreamer_{target}",
        label_note=f"{target} self-rating (1-5) > {threshold:g} is high, otherwise low",
    )


def dreamer_dataset(
    records: Iterable[tuple[int, DreamerSubject]],
    *,
    sfreq: float,
    ch_names: list[str],
    target: str,
    threshold: float,
    tail_seconds: float,
    window_seconds: float,
    step_seconds: float,
    l_freq: float | None,
    h_freq: float | None,
    name: str,
    label_note: str,
) -> EEGDataset:
    """Window ``(subject number, DreamerSubject)`` records into an ``EEGDataset``.

    The one place DREAMER-shaped recordings become trials: filter each clip,
    keep its last ``tail_seconds``, cut windows, threshold the rating. The
    real file and the simulated recording both come through here, so a run on
    the simulation exercises the code the real data will use.
    """
    if target not in DREAMER_TARGETS:
        raise ValueError(f"target must be one of {sorted(DREAMER_TARGETS)}, got '{target}'")
    cut = dict(tail_seconds=tail_seconds, window_seconds=window_seconds, step_seconds=step_seconds,
               l_freq=l_freq, h_freq=h_freq)

    Xs, ys, rows = [], [], []
    for subj, rec in records:
        clips = rec.stimuli
        scores = np.asarray(rec.scores[target], dtype=float)
        if len(scores) != len(clips):
            raise ValueError(f"subject {subj}: {len(scores)} {target} ratings for {len(clips)} clips")
        if not np.isfinite(scores).all():
            # NaN > threshold is False, which would file a missing rating under "low"
            raise ValueError(
                f"subject {subj}: missing {target} rating for clip(s) "
                f"{np.where(~np.isfinite(scores))[0].tolist()}"
            )
        for clip, raw in enumerate(clips):
            sig = np.asarray(raw, dtype=np.float64).T            # (14, samples)
            for x in tail_windows(sig, sfreq, f"subject {subj} clip {clip}", **cut):
                Xs.append(x)
                ys.append(int(scores[clip] > threshold))
                rows.append(dict(subject=subj, session=0, block=clip, order=len(rows),
                                 stimulus=clip, score=float(scores[clip])))

    return EEGDataset(
        X=np.stack(Xs), y=np.asarray(ys, dtype=int), meta=pd.DataFrame(rows), sfreq=sfreq,
        ch_names=list(ch_names), class_names=[f"low_{target}", f"high_{target}"],
        name=name, label_note=label_note,
    )
