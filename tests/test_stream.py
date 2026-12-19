import numpy as np

from eegeval.stream import StreamSimulator, trials_to_stream


class _Const:
    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_trials_to_stream_orders_by_acquisition():
    X = np.stack([np.full((2, 4), i, np.float32) for i in range(3)])
    y = np.array([0, 1, 2])
    order = np.array([2, 0, 1])   # trial 1 was recorded first, then 2, then 0
    eeg, labels = trials_to_stream(X, y, order)
    assert eeg.shape == (2, 12) and labels.shape == (12,)
    assert list(eeg[0, ::4]) == [1, 2, 0]
    assert list(labels[::4]) == [1, 2, 0]


def test_simulator_window_count_and_truth():
    eeg = np.zeros((2, 40), np.float32)
    labels = np.array([0] * 20 + [1] * 20)
    res = StreamSimulator(_Const(), sfreq=10.0, window_s=1.0, hop_s=0.5).run(eeg, labels)
    assert len(res.preds) == 7              # ends at 10, 15, ..., 40
    assert list(res.truths) == [0, 0, 0, 0, 1, 1, 1]   # window ending at 25 ties 5/5, bincount argmax -> 0
    assert res.latencies_ms.shape == (7,)
    assert res.realtime_factor > 0
