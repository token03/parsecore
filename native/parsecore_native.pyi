from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

class Difficulty:
    """Difficulty of a map under one set of mods."""

    mods: int
    stars: float
    max_pp: float
    """Performance points of a perfect lazer score."""
    max_pp_classic: float
    """Performance points of a perfect score with the Classic mod."""
    max_combo: int
    skills: dict[str, float]
    """Skill ratings, including flashlight on osu! maps with FL."""

class Beatmap:
    """A parsed ``.osu`` file, evaluated in the mode it was made for.

    Mods are the game's legacy bit flags. EZ, HD, HR, DT, NC, HT and FL are supported.
    ``ar``, ``cs`` and ``od`` replace the map's own values and are not changed by mods.
    """

    mode: int
    object_count: int
    objects_pruned: bool

    def __new__(cls, data: bytes, max_objects: int | None = None) -> Beatmap: ...
    def difficulties(
        self,
        mods: Sequence[int],
        *,
        ar: float | None = None,
        cs: float | None = None,
        od: float | None = None,
    ) -> list[Difficulty]:
        """Difficulty for every entry of ``mods``, sharing work between them."""

    def factors(
        self,
        mods: int = 0,
        *,
        ar: float | None = None,
        cs: float | None = None,
        od: float | None = None,
    ) -> dict[str, float]:
        """Structural factors of an osu! map, excluding reading and flashlight."""

    def strains(
        self,
        mods: int = 0,
        *,
        ar: float | None = None,
        cs: float | None = None,
        od: float | None = None,
    ) -> dict[str, NDArray[np.float64]]:
        """Strain of every object, or of every distinct moment in mania."""
