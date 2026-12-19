const MINUS = "−";

/** 0.5976 -> "0.598" */
export function accuracy(value) {
  return value === null || value === undefined ? "n/a" : value.toFixed(3);
}

/** 0.2318 -> "+23.2 pts", -0.0079 -> "−0.8 pts" */
export function points(value, digits = 1) {
  if (value === null || value === undefined) return "n/a";
  const scaled = value * 100;
  const rounded = Number(scaled.toFixed(digits));
  const sign = rounded > 0 ? "+" : rounded < 0 ? MINUS : "";
  return `${sign}${Math.abs(rounded).toFixed(digits)} pts`;
}

/** 0.5 -> "50%" */
export function percent(value, digits = 0) {
  return value === null || value === undefined ? "n/a" : `${(value * 100).toFixed(digits)}%`;
}

/** Signed number with a real minus sign: -2.34 -> "−2.3" */
export function signed(value, digits = 1) {
  if (value === null || value === undefined) return "n/a";
  const rounded = Number(value.toFixed(digits));
  const sign = rounded > 0 ? "+" : rounded < 0 ? MINUS : "";
  return `${sign}${Math.abs(rounded).toFixed(digits)}`;
}

export function integer(value) {
  return value === null || value === undefined ? "n/a" : value.toLocaleString("en-US");
}

/** 93.5 -> "1:33" */
export function clock(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}
