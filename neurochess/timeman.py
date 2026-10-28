"""Clock management."""
from __future__ import annotations


def allocate(remaining: float, increment: float = 0.0, ply: int = 0,
             moves_to_go: int | None = None, overhead: float = 0.15) -> float:
    """Seconds to spend on this move.

    Spends a little more in the early middlegame, where search matters most,
    and never more than a fifth of what is left on the clock.
    """
    usable = max(remaining - overhead, 0.0)
    if moves_to_go:
        horizon = moves_to_go + 1
    else:
        move_no = ply // 2
        # expect roughly 45 more moves at the start, never fewer than 22
        horizon = max(22, 45 - move_no // 2)
    # every move also costs ``overhead`` in lag, so take that out of the share
    budget = usable / horizon - overhead + 0.8 * increment
    if 8 <= ply // 2 <= 30:
        budget *= 1.25
    budget = min(budget, usable * 0.2)
    return max(budget, 0.02)
