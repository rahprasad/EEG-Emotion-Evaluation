"""A simulated recording on DREAMER's design.

DREAMER itself is released on request and is not in this repo. What is public
is its design: 23 people, 18 film clips (two for each of nine target
emotions), a 14-channel Emotiv EPOC at 128 Hz, and a 1 to 5 self-rating of
valence, arousal and dominance after every clip. This module generates a
recording with that design and hands it to ``data.dreamer_dataset``, the same
windowing and labelling code the real file goes through.

Taken from DREAMER: the counts, the channel names, the sampling rate, the
rating scale, the file layout. Generated here: every sample of signal and
every rating. No number from this module is a measurement of anyone's brain.

What it is for:

  * rehearsing the DREAMER run end to end (loader, rating threshold, class
    balance, all six protocols, both guards) before the real file arrives,
    on labels that behave like self-ratings: they differ per person for the
    same clip and are not balanced;
  * a null control. Only valence has a signal planted. Arousal ratings follow
    the clip and the person, and nothing in the signal follows them, so any
    arousal accuracy above chance is leakage by construction.

What is planted, per subject and clip:

  subject   : per-channel gain and an idle rhythm with its own frequency and
              topography (who the person is)
  block     : per-clip-viewing channel gain (drift within one recording)
  stimulus  : a fixed topography on an 18 Hz rhythm, the same for everyone
              who watches that clip (what the clip is)
  valence   : a weak pattern on a 10 Hz rhythm whose size follows that
              person's own valence rating of that clip (what they felt)

The effect sizes are the block-structure benchmark's defaults, with 1/f noise
scaled so its alpha-band power matches that benchmark's. They were fixed
before the first run and are not fitted to DREAMER or to any target result.
Topographies are random vectors over the 14 channels, not anatomy.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .data import DREAMER_CHANNELS, DREAMER_TARGETS, DreamerSubject, EEGDataset, dreamer_dataset

N_SUBJECTS = 23
N_CLIPS = 18
SFREQ = 128.0
# The shortest DREAMER clip is 65 s and the loader keeps only the last 60 s,
# so every simulated clip is 65 s. Real clips run up to 393 s.
CLIP_SECONDS = 65.0

# Target emotion, mean valence rating, mean arousal rating. Clip c shows
# emotion c % 9, so 18 clips are two per emotion as in DREAMER. The order is
# arbitrary, not the paper's, and the means are a design choice, not DREAMER's
# rating statistics: valence follows the usual sign of each emotion, arousal
# is set high for half of each valence group and low for the other half, so
# the two are uncorrelated across clips and the valence signal cannot help
# decode arousal.
EMOTIONS = (
    ("amusement", 4.0, 4.0), ("happiness", 4.0, 2.0), ("anger", 2.0, 4.0),
    ("sadness", 2.0, 2.0), ("excitement", 4.0, 4.0), ("calmness", 4.0, 2.0),
    ("fear", 2.0, 4.0), ("disgust", 2.0, 2.0), ("surprise", 3.0, 3.0),
)
NEUTRAL_RATING = 3.0


def clip_emotions(n_clips: int = N_CLIPS) -> list[str]:
    return [EMOTIONS[c % len(EMOTIONS)][0] for c in range(n_clips)]


def simulate_ratings(n_subjects: int = N_SUBJECTS, n_clips: int = N_CLIPS, subject_bias: float = 0.5,
                     rating_noise: float = 0.8, seed: int = 0) -> dict[str, np.ndarray]:
    """Integer ratings 1..5, shape (n_subjects, n_clips) per scale.

    rating = clip mean + that person's bias on that scale + noise, rounded
    and clipped. Depends only on ``seed`` and the arguments here, so changing
    a signal parameter never changes who rated what. It does depend on
    ``n_subjects`` and ``n_clips``: a smaller simulation is a different
    draw, not a subset of the full one.
    """
    if n_clips % len(EMOTIONS):
        raise ValueError(
            f"n_clips={n_clips} must be a multiple of {len(EMOTIONS)} so every target emotion "
            f"has the same number of clips"
        )
    rng = np.random.default_rng([seed, 0])
    means = dict(
        valence=np.array([EMOTIONS[c % len(EMOTIONS)][1] for c in range(n_clips)]),
        arousal=np.array([EMOTIONS[c % len(EMOTIONS)][2] for c in range(n_clips)]),
        dominance=np.full(n_clips, NEUTRAL_RATING),
    )
    ratings = {}
    for scale in sorted(DREAMER_TARGETS):
        bias = subject_bias * rng.normal(size=(n_subjects, 1))
        raw = means[scale][None, :] + bias + rating_noise * rng.normal(size=(n_subjects, n_clips))
        ratings[scale] = np.clip(np.rint(raw), 1, 5)
    return ratings


def _pink_noise(rng: np.random.Generator, n_channels: int, n_samples: int, sfreq: float) -> np.ndarray:
    """Stationary 1/f noise, unit variance per channel."""
    freqs = np.fft.rfftfreq(n_samples, 1.0 / sfreq)
    shape = np.zeros_like(freqs)
    shape[1:] = freqs[1:] ** -0.5
    spectrum = rng.normal(size=(n_channels, len(freqs))) + 1j * rng.normal(size=(n_channels, len(freqs)))
    noise = np.fft.irfft(spectrum * shape, n=n_samples, axis=-1)
    return noise / noise.std(axis=-1, keepdims=True)


def _unit_rows(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def simulate_dreamer(
    n_subjects: int = N_SUBJECTS,
    n_clips: int = N_CLIPS,
    clip_seconds: float = CLIP_SECONDS,
    sfreq: float = SFREQ,
    valence_snr: float = 0.35,
    stimulus_snr: float = 0.35,
    subject_rhythm: float = 0.5,
    subject_gain: float = 0.6,
    subject_warp: float = 1.1,
    block_gain: float = 0.35,
    noise_scale: float = 0.35,
    subject_bias: float = 0.5,
    rating_noise: float = 0.8,
    seed: int = 0,
) -> Iterator[tuple[int, DreamerSubject]]:
    """Yield ``(subject number, DreamerSubject)``, one subject at a time.

    Subjects are numbered from 1 as in the file. Each clip comes back as
    (samples, 14), the orientation ``DREAMER.mat`` uses. ``noise_scale=0.35``
    puts the alpha-band noise power at the level of ``load_synthetic``'s.
    """
    n_channels = len(DREAMER_CHANNELS)
    n_samples = int(round(clip_seconds * sfreq))
    t = np.arange(n_samples) / sfreq
    ratings = simulate_ratings(n_subjects, n_clips, subject_bias, rating_noise, seed)

    design = np.random.default_rng([seed, 1])
    valence_topo = _unit_rows(design.normal(size=(2, n_channels)))          # low, high
    stimulus_topo = _unit_rows(design.normal(size=(n_clips, n_channels)))

    for s in range(n_subjects):
        rng = np.random.default_rng([seed, 2, s])
        warp = np.eye(n_channels) + subject_warp * rng.normal(size=(n_channels, n_channels)) / np.sqrt(n_channels)
        warped = _unit_rows(valence_topo @ warp.T)
        gain_s = np.exp(subject_gain * rng.normal(size=n_channels))
        idle_topo = _unit_rows(rng.normal(size=n_channels))
        idle_freq = rng.uniform(7.5, 12.5)

        clips = []
        for c in range(n_clips):
            gain_b = np.exp(block_gain * rng.normal(size=n_channels))
            phase = rng.uniform(0, 2 * np.pi, size=3)
            felt = (ratings["valence"][s, c] - NEUTRAL_RATING) / 2.0      # -1..1, 0 at a rating of 3
            pattern = max(felt, 0.0) * warped[1] + max(-felt, 0.0) * warped[0]
            sig = (
                noise_scale * _pink_noise(rng, n_channels, n_samples, sfreq) * (gain_s * gain_b)[:, None]
                + subject_rhythm * idle_topo[:, None] * np.sin(2 * np.pi * idle_freq * t + phase[0])[None, :]
                + stimulus_snr * stimulus_topo[c][:, None] * np.sin(2 * np.pi * 18.0 * t + phase[1])[None, :]
                + valence_snr * pattern[:, None] * np.sin(2 * np.pi * 10.0 * t + phase[2])[None, :]
            )
            clips.append(sig.T)
        yield s + 1, DreamerSubject(stimuli=tuple(clips), scores={k: v[s] for k, v in ratings.items()})


def load_dreamer_sim(
    target: str = "valence",
    threshold: float = 3.0,
    tail_seconds: float = 60.0,
    window_seconds: float = 4.0,
    step_seconds: float = 4.0,
    l_freq: float | None = 1.0,
    h_freq: float | None = 45.0,
    **simulation,
) -> EEGDataset:
    """The simulated recording as an ``EEGDataset``, via the DREAMER windowing code.

    Defaults match ``load_dreamer``. ``simulation`` is passed to
    ``simulate_dreamer`` (``seed``, ``n_subjects``, effect sizes, ...).
    """
    sfreq = float(simulation.get("sfreq", SFREQ))
    return dreamer_dataset(
        simulate_dreamer(**simulation), sfreq=sfreq, ch_names=list(DREAMER_CHANNELS),
        target=target, threshold=threshold, tail_seconds=tail_seconds, window_seconds=window_seconds,
        step_seconds=step_seconds, l_freq=l_freq, h_freq=h_freq, name=f"dreamer_sim_{target}",
        label_note=(f"simulated {target} self-rating (1-5) > {threshold:g} is high, otherwise low. "
                    "Ratings and signal are generated on DREAMER's design; none of it is DREAMER data"),
    )


def save_dreamer_mat(path: str | Path, records, *, sfreq: float) -> Path:
    """Write records in the documented ``DREAMER.mat`` layout.

    ``sfreq`` must be the rate the records were simulated at. It has no
    default because the file states its own sampling rate and the loader
    trusts it for window and filter timing.

    Lets the simulated recording go through ``load_dreamer`` and the
    ``--dataset dreamer`` command exactly as the real file will. The baseline
    recordings are one-sample placeholders; the loader does not read them.
    """
    import scipy.io

    records = list(records)
    data = np.empty(len(records), dtype=object)
    for i, (_, rec) in enumerate(records):
        stimuli = np.empty(len(rec.stimuli), dtype=object)
        baseline = np.empty(len(rec.stimuli), dtype=object)
        for c, clip in enumerate(rec.stimuli):
            stimuli[c] = np.asarray(clip, dtype=np.float64)
            baseline[c] = np.zeros((1, clip.shape[1]))
        data[i] = dict(
            EEG=dict(stimuli=stimuli, baseline=baseline),
            **{DREAMER_TARGETS[k]: np.asarray(v, dtype=float) for k, v in rec.scores.items()},
        )
    path = Path(path)
    scipy.io.savemat(path, dict(DREAMER=dict(
        Data=data, EEG_SamplingRate=float(sfreq),
        EEG_Electrodes=np.array(DREAMER_CHANNELS, dtype=object),
        noOfSubjects=float(len(records)), noOfVideoSequences=float(len(records[0][1].stimuli)),
    )))
    return path
