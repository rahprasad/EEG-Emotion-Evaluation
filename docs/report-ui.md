# Report UI

A static page that shows the same results. It opens with the study in four
steps (what was given, what is tested, the data, the result), then the detail:
what each split holds out (an
animated grid driven by the real split code), every model under every split,
the leakage and class-balance tables, per-subject LOSO spread, the test suite,
and scalp maps.

```bash
python scripts/export_ui.py            # reports/*.csv + pytest results -> ui/data/report.json
python scripts/export_ui.py --topo     # also scalp maps and the replay (needs data/physionet, a few minutes)
python scripts/serve_ui.py             # http://127.0.0.1:4173
```

Step one of the page lists scores published with FACED and DREAMER. Those are
other people's results, stored in `uiexport.PUBLISHED` with their source and
with whether the figure was read in the paper or only as quoted by later
papers (the DREAMER paper could not be opened, so its figure is the latter).

No build step and no dependencies: plain ES modules, canvas and SVG. The page
reads only the two JSON files the exporter writes, and `tests/test_uiexport.py`
checks the exporter's output against the fold CSVs it was given. The CSVs in
`reports/` are gitignored, so on a fresh clone the page shows the exported
JSON in `ui/data/`; re-exporting needs `run_eval.py` to have been run first. `cd ui && npm test` runs the
unit tests for the interpolation, scales and playback code (Node's built-in
test runner).

The scalp view shows three things, all in sensor space:

- **Class contrast.** Mu (8 to 13 Hz) and beta power for right-hand minus
  left-hand imagery, differenced inside each subject and averaged over 109.
  The expected lateralisation is there and it is small: mu power is 2.3% lower
  at C3 and 4.4% higher at C4 for right-hand imagery. A few percent of band
  power is what the decoders have to work with, which fits accuracies in the
  high fifties.
- **Decoder pattern.** The band-power model's weights converted to an
  activation pattern (Haufe et al. 2014), because raw weights can be large on
  electrodes that carry only noise the model is cancelling.
- **Replay.** The held-out subject streamed through the decoder, with the
  scalp map, the true class and the decoder's answer for each window.

These are electrodes, not neurons. Scalp EEG measures summed fields from
large patches of cortex, blurred by the skull. The maps are interpolated
between 64 sensors for display. Nothing here localises a source, and the
page says so next to the map.
