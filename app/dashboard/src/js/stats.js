/* The only figure computed in the page: exact McNemar for any two runs.
   The self-test checks it against the Python results stored with the data. */
GD.mcnemar = function (bitsA, bitsB, include) {
  let both = 0; let aOnly = 0; let bOnly = 0; let neither = 0;
  for (let i = 0; i < bitsA.length; i += 1) {
    if (include && !include(i)) continue;
    const a = bitsA[i] === "1";
    const b = bitsB[i] === "1";
    if (a && b) both += 1; else if (a) aOnly += 1; else if (b) bOnly += 1; else neither += 1;
  }
  const n = aOnly + bOnly;
  let p = 1;
  if (n > 0) {
    const k = Math.min(aOnly, bOnly);
    let term = Math.pow(0.5, n); /* n is at most a few hundred, so this stays above zero */
    let sum = term;
    for (let i = 0; i < k; i += 1) { term *= (n - i) / (i + 1); sum += term; }
    p = Math.min(1, 2 * sum);
  }
  return { both, aOnly, bOnly, neither, p, n: both + aOnly + bOnly + neither };
};
/* which test photos count: all, or without the near-duplicates of training photos */
GD.keep = (where) => (where === "test_no_dup" ? (i) => !GD.data.images[i].dup : null);
