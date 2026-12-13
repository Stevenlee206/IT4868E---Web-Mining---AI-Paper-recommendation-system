"""Tạo fold cho kịch bản warm-start."""

import numpy as np

from ..common import packed_contains
from .base import FoldBuilder


def _validation_sample(users, fraction, rng, keep_one=False):
    """
    Randomly select a fraction of the number of users for validation.

    The fractional part is randomly rounded, so that articles with few saves are not forced to
    always have one validation. keep_one=True retains at least one user
    for training.
    """
    expected = len(users) * fraction
    count = int(np.floor(expected))
    count += int(rng.random() < expected - count)
    count = min(count, max(0, len(users) - int(keep_one)))
    return rng.permutation(users)[:count]


class WarmFoldBuilder(FoldBuilder):
    """Warm-start: bài báo ở test vẫn có lượt lưu trong training.

    Với mỗi bài báo đủ điều kiện (ít nhất n_folds lượt lưu), các cặp
    user-bài báo được chia đều vào các fold. Cặp đã lưu (1) và chưa lưu (0)
    được chia riêng. Bài báo quá ít lượt lưu luôn nằm trong training.
    """

    def assign_outer(self, rng):
        n_users, n_items, n_folds = self.n_users, self.n_items, self.n_folds
        # Dạng CSC để lấy nhanh danh sách user đã lưu một bài báo.
        self.csc = csc = self.original.tocsc()
        self.eligible = eligible = np.flatnonzero(np.diff(csc.indptr) >= n_folds)
        if not eligible.size:
            raise ValueError(f"Warm CV needs at least one article with >= {n_folds} saves")

        # pair_fold[bài báo, user] = số fold. -1 là luôn thuộc training.
        pair_fold = np.full((n_items, n_users), -1, dtype=np.int8)
        for item in eligible:
            positives = csc.indices[csc.indptr[item] : csc.indptr[item + 1]]
            is_zero = np.ones(n_users, dtype=bool)
            is_zero[positives] = False
            # Chia riêng nhóm 1 và nhóm 0 để fold nào cũng có đủ cả hai.
            # offset ngẫu nhiên để phần dư không luôn rơi vào fold đầu.
            for users in (positives, np.flatnonzero(is_zero)):
                shuffled = rng.permutation(users)
                offset = int(rng.integers(n_folds))
                pair_fold[item, shuffled] = (np.arange(len(users)) + offset) % n_folds

        # Fold mà mỗi lượt lưu được dùng làm test.
        self.positive_outer_fold = pair_fold[self.cols, self.rows]
        # Đổi tỉ lệ trên toàn bộ dữ liệu thành tỉ lệ trên phần không phải test.
        self.inner_fraction = self.validation_fraction / (1 - 1 / n_folds)
        self.pair_fold = pair_fold

    def build(self, fold, inner_rng):
        csc, pair_fold, eligible = self.csc, self.pair_fold, self.eligible
        # Mask nén bit [user, bài báo]: tp cho test, vp cho validation.
        tp = np.packbits(pair_fold == fold, axis=0, bitorder="little").T.copy()
        vp = np.zeros_like(tp)
        for item in eligible:
            positives = csc.indices[csc.indptr[item] : csc.indptr[item + 1]]
            # Chỉ lấy validation từ các cặp không thuộc test.
            remaining_positive = positives[pair_fold[item, positives] != fold]
            zero_mask = pair_fold[item] != fold
            zero_mask[positives] = False
            for users, keep_one in (
                (remaining_positive, True),
                (np.flatnonzero(zero_mask), False),
            ):
                chosen = _validation_sample(users, self.inner_fraction, inner_rng, keep_one)
                # Bật bit của bài báo `item` cho các user được chọn.
                vp[chosen, item // 8] |= np.uint8(1 << (item % 8))

        is_test = self.positive_outer_fold == fold
        is_val = packed_contains(vp, self.rows, self.cols)
        return is_val, is_test, self.all_items, eligible, eligible, vp, tp
