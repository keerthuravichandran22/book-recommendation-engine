"""Ranking metrics over the full catalogue."""
import numpy as np


def seen_books(users, books, n_users):
    """List of already-liked books for each user."""
    order = np.argsort(users, kind="stable")
    ends = np.cumsum(np.bincount(users, minlength=n_users))
    return np.split(books[order], ends[:-1])


def evaluate(score_fn, targets, seen, users, k=10, batch=1000):
    """Hit Rate@k and NDCG@k for one held-out book per user.

    The held-out book is ranked against every book the user has not liked yet.
    """
    ranks = []
    for start in range(0, len(users), batch):
        chunk = users[start:start + batch]
        scores = np.array(score_fn(chunk), dtype=np.float32)
        for row, user in enumerate(chunk):
            scores[row, seen[user]] = -np.inf
        target_scores = scores[np.arange(len(chunk)), targets[chunk]]
        ranks.append((scores > target_scores[:, None]).sum(axis=1))
    ranks = np.concatenate(ranks)
    hit = ranks < k
    return {f"hit_rate@{k}": float(hit.mean()),
            f"ndcg@{k}": float(np.where(hit, 1 / np.log2(ranks + 2), 0).mean())}
