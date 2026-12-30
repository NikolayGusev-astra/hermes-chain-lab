"""Experimental ranking, calibrated on one Flash deployment, not GPU time."""
from typing import NamedTuple


class Option(NamedTuple):
    span: tuple[int, int]
    merge_input: int
    output: int
    replay: int
    saved: int

    def estimate(self):
        # Assume cold merge input and one replay of the changed suffix.
        return (self.merge_input + self.replay) / 872 + self.output / 68


def choose(options, skips, near_target):
    oldest = options[0]
    if skips >= 3:
        return oldest.span
    eligible = [o for o in options if o.saved > 0 and 5 * o.saved >= 4 * oldest.saved]
    if not eligible:
        return oldest.span
    best = min(eligible, key=lambda o: o.estimate() / o.saved)
    # Close to target only, batch one more append if three full rereads
    # of the saved tokens would still not pay for this merge.
    if near_target and not skips and best.estimate() > 3 * best.saved / 872:
        return None
    return best.span
