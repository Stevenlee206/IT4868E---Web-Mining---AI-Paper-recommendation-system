import numpy as np
import pytest

from paperrec.ablations.user_groups import activity_groups


def test_activity_groups_cover_every_user_once():
    saves = np.array([10, 12, 16, 17, 20, 31, 32, 90, 403])
    groups = activity_groups(saves)

    assert [g.key for g in groups] == ["light", "medium", "heavy"]
    assert np.array_equal(np.sort(np.concatenate([g.users for g in groups])), np.arange(9))
    assert groups[0].max_saves < groups[1].min_saves
    assert groups[1].max_saves < groups[2].min_saves


def test_activity_groups_keep_ties_together():
    groups = activity_groups([1, 1, 1, 1, 2, 3, 4, 5, 6])

    assert np.array_equal(groups[0].users, [0, 1, 2, 3])


def test_activity_groups_reject_uniform_counts():
    with pytest.raises(ValueError, match="three groups"):
        activity_groups([10] * 9)
