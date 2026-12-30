"""Fixed wall sets: everything that defines one flight's conditions, from a set name and an index.

Each set has its own set code and a fixed number of walls:

    train: code 0, 20,000 walls. Used by NSGA-II and random search.
    dev_val: code 1, 50 walls. Former validation walls, seen during debugging, now a dev set.
    dev: code 2, 100 walls. Former test walls, kept for development and debugging.
    dev_harder: code 3, 50 walls. Former harder walls, kept for development and debugging.
    dev_test: code 4, 100 walls. Former test walls, seen during debugging, now a dev set.
    harder: code 5, 50 walls. Held out. Deeper features, strong gusts, more glass dropouts
        and a heavier hose.
    val2: code 6, 50 walls. Used to pick controllers from the Pareto fronts.
    test2: code 7, 100 walls. Held out. Each wall is flown at all 3 gust levels (300 flights).
    dev_curtain: code 8, 100 walls. Glass curtain walls, for development.
    dev_curtain_harder: code 9, 50 walls. Glass curtain walls with sun fins, harder recipe, for
        development.
    search2: code 10, 12 walls. Second-round search walls: 6 punched, 4 curtain, 2 curtain
        with fins, each at a fixed gust level (SEARCH_WALLS).
    val3: code 11, 50 walls. Second-round validation. Wall type by index mod 3.
    test3: code 12, 100 walls. Held out. Second-round final test, every wall at all 3 gust levels.
    harder2: code 13, 50 walls. Held out. Second-round harder test, harder recipe, strong gusts.
    search3: code 14, 18 walls. Third-round search walls: every wall type at every gust level,
        twice (ROUND3_SETS rule below).
    val4: code 15, 200 walls. Third-round validation.
    test4: code 16, 900 walls. Held out. Third-round final test; each wall flown once, at its own
        gust level, so every flight is an independent wall (300 per gust level).
    harder3: code 17, 150 walls. Held out. Third-round harder test, harder recipe, 50 walls per
        gust level.
    dev3: code 18, 60 walls. Development walls built like the third-round sets (same rule for
        wall type and gust level, no vertical fins), for checks before any run.

Third-round sets (ROUND3_SETS) use one rule for wall type and gust level: walls come in blocks
of three (indices 3b, 3b+1, 3b+2); wall i is WALL_TYPES[i % 3] at GUST_LEVELS[(i % 3 + i // 3)
% 3]. Each block holds every wall type once and every gust level once, so type and gust are
balanced and never tied to each other (search3: 2 walls per type and gust; test4: 100).
Third-round fin walls have horizontal fins only (no vertical fins).

Each wall gets independent seeds, drawn from np.random.SeedSequence([set_code, index,
stream]) with stream 0 for the facade, 1 for the gusts, 2 for the sensor noise and 3 for the wall
type (punched or curtain; drawn only in sets listed in CURTAIN_SHARE). The gust seed
does not depend on the gust level, so one wall flown at none, moderate and strong sees gusts at
the same times. An index outside a set's size raises IndexError. check_disjoint() confirms that
no facade seed appears twice across all sets.

Per flight we randomize the facade, gust level, glass dropout rate, hose weight and pump
position. The same (set, index, gust) always gives the same flight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wallsweep.hose import Hose
from wallsweep.world import Facade, FacadeAviary, Gusts, sample_curtain_facade, sample_facade

GUST_LEVELS = ("none", "moderate", "strong")

SETS = {
    "train": (0, 20_000),
    "dev_val": (1, 50),
    "dev": (2, 100),
    "dev_harder": (3, 50),
    "dev_test": (4, 100),
    "harder": (5, 50),
    "val2": (6, 50),
    "test2": (7, 100),
    "dev_curtain": (8, 100),
    "dev_curtain_harder": (9, 50),
    "search2": (10, 12),
    "val3": (11, 50),
    "test3": (12, 100),
    "harder2": (13, 50),
    "search3": (14, 18),
    "val4": (15, 200),
    "test4": (16, 900),
    "harder3": (17, 150),
    "dev3": (18, 60),
}
# Second round.
VAL_SET = "val3"
TEST_SET = "test3"
HARDER_TEST_SET = "harder2"
SEARCH_SET = "search2"
SET_CODE = {name: code for name, (code, _) in SETS.items()}
HARDER_SETS = ("harder", "dev_harder", "dev_curtain_harder", "harder2", "harder3")
# Third round (see the module docstring).
ROUND3 = {"search": "search3", "val": "val4", "test": "test4", "harder": "harder3"}
ROUND3_SETS = (*ROUND3.values(), "dev3")

WALL_TYPES = ("punched", "curtain", "curtain_fins")
# Share of curtain walls per set for the development sets (drawn from the wall-type stream;
# curtain walls in a harder set get fins). Sets not listed and not below are punched only and
# never draw a wall type, so their walls are exactly what they were before curtain walls existed.
CURTAIN_SHARE = {"dev_curtain": 1.0, "dev_curtain_harder": 1.0}
# Search walls: type by index, gust level fixed per wall.
SEARCH_WALLS = (
    (0, "none"), (1, "moderate"), (2, "moderate"), (3, "strong"), (4, "strong"), (5, "strong"),
    (6, "none"), (7, "moderate"), (8, "strong"), (9, "strong"),
    (10, "moderate"), (11, "strong"),
)
SEARCH_TYPES = ("punched",) * 6 + ("curtain",) * 4 + ("curtain_fins",) * 2
# Validation and test sets: type by index mod 3, so each set is split evenly.
TYPE_BY_INDEX_SETS = ("val3", "test3", "harder2")

FACADE_STREAM = 0
GUST_STREAM = 1
NOISE_STREAM = 2
WALLTYPE_STREAM = 3
MISC_STREAM = 642


def _seed(set_code: int, index: int, stream: int) -> int:
    ss = np.random.SeedSequence([set_code, index, stream])
    return int(ss.generate_state(1, np.uint64)[0])


@dataclass(frozen=True)
class Conditions:
    set: str
    index: int
    seed: int
    gust_seed: int
    noise_seed: int
    facade: Facade
    gust_level: str
    glass_dropout: float
    hose: Hose
    wall_type: str = "punched"

    def make_env(self, gui: bool = False, ultrasound: bool = False) -> FacadeAviary:
        """A fresh simulator for this flight."""
        return FacadeAviary(
            self.facade,
            gusts=Gusts(self.gust_level, seed=self.gust_seed),
            hose=self.hose,
            gui=gui,
            noise_seed=self.noise_seed,
            glass_dropout=self.glass_dropout,
            ultrasound=ultrasound,
        )

    def __str__(self) -> str:
        return (
            f"{self.set}[{self.index}] seed {self.seed}: gusts {self.gust_level}, "
            f"glass dropout {self.glass_dropout:.0%}, hose {self.hose.grams_per_m:.1f} g/m"
        )


def set_size(name: str) -> int:
    return SETS[name][1]


def wall_type(set_name: str, index: int) -> str:
    """punched, curtain or curtain_fins."""
    code = SETS[set_name][0]
    if set_name == SEARCH_SET:
        return SEARCH_TYPES[index]
    if set_name in TYPE_BY_INDEX_SETS or set_name in ROUND3_SETS:
        return WALL_TYPES[index % 3]
    share = CURTAIN_SHARE.get(set_name, 0.0)
    if share > 0 and np.random.default_rng(_seed(code, index, WALLTYPE_STREAM)).random() < share:
        return "curtain_fins" if set_name in HARDER_SETS else "curtain"
    return "punched"


def round3_gust(index: int) -> str:
    """Gust level of wall `index` in a third-round set."""
    return GUST_LEVELS[(index % 3 + index // 3) % 3]


def conditions(set_name: str, index: int, gust: str | None = None) -> Conditions:
    """Conditions for wall `index` of a set. `gust` overrides the set's gust level (the test2
    set is meant to be flown at all three)."""
    code, size = SETS[set_name]
    if index < 0 or index >= size:
        raise IndexError(f"{set_name} has {size} walls; index {index} is out of range")
    harder = set_name in HARDER_SETS
    rng = np.random.default_rng([code, index, MISC_STREAM])

    if gust is None and set_name in ROUND3_SETS:
        gust = round3_gust(index)
    elif gust is None:
        gust = "strong" if harder else str(rng.choice(GUST_LEVELS))
    elif gust not in GUST_LEVELS:
        raise ValueError(f"gust must be one of {GUST_LEVELS}")

    dropout = rng.uniform(0.3, 0.5) if harder else rng.uniform(0.0, 0.3)
    grams = (4.5 if harder else 3.0) * rng.uniform(0.8, 1.2)
    pump = (rng.uniform(-0.8, -0.5), rng.uniform(-0.3, 0.3), 0.0)

    facade_seed = _seed(code, index, FACADE_STREAM)
    kind = wall_type(set_name, index)
    if kind == "punched":
        facade = sample_facade(facade_seed, harder=harder)
    else:
        facade = sample_curtain_facade(facade_seed, harder=harder, fins=kind == "curtain_fins",
                                       vertical_fins=set_name not in ROUND3_SETS)
    return Conditions(
        set=set_name,
        index=index,
        seed=facade_seed,
        gust_seed=_seed(code, index, GUST_STREAM),
        noise_seed=_seed(code, index, NOISE_STREAM),
        facade=facade,
        gust_level=gust,
        glass_dropout=float(dropout),
        hose=Hose(grams_per_m=float(grams), pump_local=pump),
        wall_type=kind,
    )


def check_disjoint() -> None:
    """Assert that no facade seed appears twice across all sets."""
    seeds = [_seed(code, i, FACADE_STREAM) for code, size in SETS.values() for i in range(size)]
    total = sum(size for _, size in SETS.values())
    assert len(seeds) == total
    assert len(set(seeds)) == total, f"{total - len(set(seeds))} duplicate facade seeds"


TRAINING_WALLS = ((0, "none"), (1, "moderate"), (2, "moderate"), (3, "strong"), (4, "strong"))


def training_flights() -> list[Conditions]:
    """The 5 training flights every search candidate flies: (train index, gust level)."""
    return [conditions("train", i, g) for i, g in TRAINING_WALLS]


def search_flights() -> list[Conditions]:
    """The 12 search flights every second-round candidate flies."""
    return [conditions(SEARCH_SET, i, g) for i, g in SEARCH_WALLS]


def val_flights() -> list[Conditions]:
    """The 50 validation flights: every validation wall at its own gust level."""
    return [conditions(VAL_SET, i) for i in range(set_size(VAL_SET))]


def final_test_flights() -> list[Conditions]:
    """The 300 final test flights: every test wall at every gust level."""
    return [conditions(TEST_SET, i, g) for i in range(set_size(TEST_SET)) for g in GUST_LEVELS]


def round3_flights(role: str) -> list[Conditions]:
    """Every wall of a third-round set at its own gust level. role: search, val, test or
    harder."""
    name = ROUND3[role]
    return [conditions(name, i) for i in range(set_size(name))]
