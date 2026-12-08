"""Check the moonwalk schedule's numbers by hand (no sim).

The pivot must advance d EVERY glide so the trunk (which travels d per glide)
stays over the pivot, and the slider must cover 2d from the previous pivot to
the next one.  Prints the table for d = 2 cm.

    python check_schedule.py
"""

from __future__ import annotations

import torch

D = 0.02
N_GLIDES = 4
GLIDE_S = 2.5
PERIOD = 5.0


def schedule(phi: float) -> tuple[list[float], list[float]]:
    t = phi * PERIOD
    dur = GLIDE_S / N_GLIDES
    k = max(0, min(N_GLIDES - 1, int(t / dur)))
    p = min(1.0, max(0.0, (t - k * dur) / dur))

    j = k // 2
    even = k % 2 == 0

    left_anchor = -2.0 * D * j
    right_anchor = -(2.0 * j + 1.0) * D
    left_slide_from = -2.0 * D * j
    left_slide_to = -(2.0 * j + 2.0) * D
    right_slide_from = 0.0 if j == 0 else -(2.0 * j - 1.0) * D
    right_slide_to = -(2.0 * j + 1.0) * D

    left = left_anchor if even else left_slide_from + (left_slide_to - left_slide_from) * p
    right = right_slide_from + (right_slide_to - right_slide_from) * p if even else right_anchor
    anchor = "L" if even else "R"
    return [left, right], [1.0 if even else 0.0, 0.0 if even else 1.0]


def main() -> int:
    print("  glide   t      left    right   anchor   pivot    trunk")
    for k in range(N_GLIDES):
        dur = GLIDE_S / N_GLIDES
        for frac, label in ((0.0, "start"), (0.5, "mid"), (0.999, "end")):
            t = k * dur + frac * dur
            phi = t / PERIOD
            tgt, mask = schedule(phi)
            anchor = 0 if mask[0] > 0.5 else 1
            pivot = tgt[anchor]
            trunk = -0.032 * min(t, GLIDE_S)
            print(
                f"    {k}     {t:4.2f}  {tgt[0]:+.3f}  {tgt[1]:+.3f}    "
                f"{'L' if anchor == 0 else 'R'}      {pivot:+.3f}  {trunk:+.3f}"
                f"   {'' if abs(pivot - trunk) < 0.006 else '  <-- CoM off the pivot'}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
