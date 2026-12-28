# SPDX-License-Identifier: Apache-2.0
"""Reproduce the paired Mini and Nano summaries from comparison.csv."""
import csv
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

CSV = Path(__file__).with_name("comparison.csv")
SEED = 106
RESAMPLES = 20_000


def paired_interval(differences):
    """Resample sentences with replacement, keeping each Mini/Nano pair intact."""
    rng = Random(SEED)
    n = len(differences)
    means = (fmean(rng.choices(differences, k=n)) for _ in range(RESAMPLES))
    # Forty equal intervals put the first and last cuts at 2.5% and 97.5%.
    cuts = quantiles(means, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def summarize(label, rows):
    def deltas(metric):
        return [float(r["nano_" + metric]) - float(r["mini_" + metric]) for r in rows]

    def mean_distance(metric):
        return fmean(map(abs, deltas(metric)))

    words = sum(int(r["reference_words"]) for r in rows)
    print(f"\n{label}  |  {len(rows)} sentences  |  {words:,} reference words")
    for model in ("mini", "nano"):
        edits = sum(int(r[model + "_word_edits"]) for r in rows)
        score = fmean(float(r[model + "_utmos"]) for r in rows)
        duration = sum(float(r[model + "_duration_s"]) for r in rows)
        print(f"  {model.title()}  UTMOS {score:.5f}  |  word edits {edits}  |  "
              f"WER {edits / words:.3%}  |  {duration:.2f} s")

    scores = deltas("utmos")
    lo, hi = paired_interval(scores)
    print(f"  Nano minus Mini UTMOS {fmean(scores):+.5f}  |  95% CI [{lo:+.5f}, {hi:+.5f}]")
    print(f"  Mean absolute differences  |  duration {1000 * mean_distance('duration_s'):.1f} ms"
          f"  |  median F0 {mean_distance('median_f0_hz'):.2f} Hz"
          f"  |  F0 span {mean_distance('f0_span_semitones'):.2f} semitones")


def main():
    with CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    panels = {}
    for row in rows:
        panels.setdefault(row["panel"], []).append(row)
    print(f"Paired percentile bootstrap  |  {RESAMPLES:,} resamples  |  seed {SEED}")
    for label, group in panels.items():
        summarize(label, group)
    summarize("All panels combined (includes development)", rows)


if __name__ == "__main__":
    main()
