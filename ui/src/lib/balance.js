// Reading accuracy when classes are unequal.

/** Balanced accuracy of a model with no skill: one over the number of classes. */
export function noSkill(nClasses) {
  return 1 / nClasses;
}

/**
 * True when the largest class is big enough that accuracy and balanced
 * accuracy tell different stories (majority share at least `margin` above
 * an even split).
 */
export function classesUnequal(dataset, margin = 0.05) {
  if (!dataset.n_classes || dataset.chance === null || dataset.chance === undefined) return false;
  return dataset.chance - noSkill(dataset.n_classes) >= margin;
}
