"""What each experiment round searches on: wall sets, search ranges and the speed cap.

Round 2 is the graded version (tag v1.0) and must keep reproducing exactly, so its values never
change. Round 3 is the paper: balanced search walls without vertical fins (conditions.py), a
wider sweep-speed range (controller.BOUNDS_R3) and a matching horizontal speed cap.
"""

from __future__ import annotations

from dataclasses import dataclass

from wallsweep.adapter import MAX_SPEED_XY
from wallsweep.conditions import ROUND3, SEARCH_SET, SEARCH_WALLS, round3_gust, set_size
from wallsweep.controller import BOUNDS, BOUNDS_R3


@dataclass(frozen=True)
class Round:
    number: int
    search_set: str
    search_walls: tuple[tuple[int, str], ...]  # (index, gust level) in search_set
    bounds: dict
    max_speed_xy: float  # adapter speed cap (m/s); round 3: >= hypot(0.80 sweep, 0.30 standoff)
    results: str


ROUNDS = {
    2: Round(2, SEARCH_SET, tuple(SEARCH_WALLS), BOUNDS, MAX_SPEED_XY, "results/round2"),
    3: Round(3, ROUND3["search"],
             tuple((i, round3_gust(i)) for i in range(set_size(ROUND3["search"]))),
             BOUNDS_R3, 0.90, "results/round3"),
}
