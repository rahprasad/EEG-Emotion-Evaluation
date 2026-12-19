// Formatting for the study summary. The numbers, the ranges across models and
// the "at guessing" flags are all written by the exporter (`headline`).

// The four rules that tighten one after another. Within-subject and the
// size-matched control sit beside this ladder and are explained under Splits.
export const LADDER = ["naive_trial", "block_kfold", "loso", "loso_stimulus"];

/** "0.64 to 0.67", or one number when both ends round to the same value. */
export function spanText(stage, digits = 2) {
  if (!stage) return "n/a";
  const [lo, hi] = [stage.lo, stage.hi].map((v) => v.toFixed(digits));
  return lo === hi ? lo : `${lo} to ${hi}`;
}

/** For each rule on the ladder, which of the three shortcuts it leaves open. */
export function ladder(dataset) {
  return LADDER.filter((p) => dataset.leakage?.[p]).map((protocol) => {
    const seen = dataset.leakage[protocol];
    return { protocol, open: { viewing: seen.blocks > 0, person: seen.subjects > 0, clip: (seen.stimuli ?? 0) > 0 } };
  });
}

/** Datasets for the summary: run, not marked secondary, real emotion recordings first. */
export function summaryOrder(datasets) {
  const rank = { real_copy: 0, real: 1, simulated: 2, synthetic: 3 };
  return datasets
    .filter((d) => d.status === "run" && !d.secondary && d.headline)
    .map((d, i) => [d, i])
    .sort(([a, i], [b, j]) => (rank[a.kind] ?? 9) - (rank[b.kind] ?? 9) || i - j)
    .map(([d]) => d);
}

/** Run each [name, fn] in turn. One section failing must not blank the rest of the page. */
export function runSections(sections) {
  const failed = [];
  for (const [name, start] of sections) {
    try {
      start();
    } catch (error) {
      failed.push({ name, message: error.message });
    }
  }
  return failed;
}

/** The link if it is plain https, otherwise null. The JSON is data, so it is not trusted as a URL. */
export function safeLink(url) {
  return typeof url === "string" && /^https:\/\//.test(url) ? url : null;
}

// The simulated arousal run has no signal planted. If its new-person score is
// not flagged as guessing, the page says so: that margin is what noise looks like.
const NULL_CONTROL = "dreamer_sim_arousal";

export function unflaggedNull(datasets) {
  const control = datasets.find((d) => d.id === NULL_CONTROL && d.status === "run");
  const stage = control?.headline?.person;
  return stage && !stage.at_guessing ? control : null;
}
