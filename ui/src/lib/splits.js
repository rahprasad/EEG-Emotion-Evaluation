// Read a fold from the split diagram. A fold is a string with one character
// per trial: "r" train, "e" test, "u" used by neither.

export function statusCounts(status) {
  const counts = { train: 0, test: 0, unused: 0 };
  for (const c of status) counts[c === "r" ? "train" : c === "e" ? "test" : "unused"] += 1;
  return counts;
}

/** rows[subject][stimulus] = { position, label, ticks } with ticks like "rree". */
export function blockGrid(splits, status) {
  const rows = Array.from({ length: splits.n_subjects }, () =>
    Array.from({ length: splits.n_stimuli }, () => ({ position: null, label: null, ticks: "" })));
  splits.trials.forEach((trial, i) => {
    const cell = rows[trial.subject][trial.stimulus];
    cell.position = trial.position;
    cell.label = trial.label;
    cell.ticks += status[i];
  });
  return rows;
}

function seenFraction(testKeys, trainKeys) {
  if (testKeys.size === 0) return null;
  let seen = 0;
  for (const key of testKeys) if (trainKeys.has(key)) seen += 1;
  return seen / testKeys.size;
}

/** Of the blocks / people / clips in the test set, what fraction is also in train? */
export function leakFractions(trials, status) {
  const sets = { r: { blocks: new Set(), subjects: new Set(), stimuli: new Set() },
                 e: { blocks: new Set(), subjects: new Set(), stimuli: new Set() } };
  trials.forEach((trial, i) => {
    const side = sets[status[i]];
    if (!side) return;
    side.blocks.add(`${trial.subject}:${trial.position}`);
    side.subjects.add(trial.subject);
    side.stimuli.add(trial.stimulus);
  });
  return {
    blocks: seenFraction(sets.e.blocks, sets.r.blocks),
    subjects: seenFraction(sets.e.subjects, sets.r.subjects),
    stimuli: seenFraction(sets.e.stimuli, sets.r.stimuli),
  };
}
