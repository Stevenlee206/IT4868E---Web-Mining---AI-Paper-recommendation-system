"""Split users into activity groups by the number of papers they saved."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UserGroup:
    key: str
    label: str
    min_saves: int
    max_saves: int
    users: np.ndarray  # user IDs, sorted


def activity_groups(saves_per_user) -> list[UserGroup]:
    """Three groups of similar size, cut at the tertiles of the save counts.

    The total library size is used, so a user stays in one group across folds and
    scenarios. Users tied at a cut point all go to the lower group.
    """
    saves = np.asarray(saves_per_user)
    low_cut, high_cut = np.quantile(saves, (1 / 3, 2 / 3), method="lower")
    masks = (saves <= low_cut, (saves > low_cut) & (saves <= high_cut), saves > high_cut)
    names = (("light", "Lưu ít"), ("medium", "Lưu trung bình"), ("heavy", "Lưu nhiều"))
    groups = []
    for (key, label), mask in zip(names, masks, strict=True):
        if not mask.any():
            raise ValueError("Save counts are too uniform to form three groups")
        groups.append(
            UserGroup(
                key, label, int(saves[mask].min()), int(saves[mask].max()), np.flatnonzero(mask)
            )
        )
    return groups
