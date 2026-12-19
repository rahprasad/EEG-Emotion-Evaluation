// Shareable view state lives in the URL: ?data=physionet_mi&protocol=loso&map=replay

/** Pick `params[key]` if it is one of `allowed`, otherwise the fallback. */
export function pick(params, key, allowed, fallback) {
  const value = params.get(key);
  return allowed.includes(value) ? value : fallback;
}

export function readParams(search = window.location.search) {
  return new URLSearchParams(search);
}

export function writeParam(key, value) {
  const url = new URL(window.location.href);
  url.searchParams.set(key, value);
  window.history.replaceState(null, "", url);
}
