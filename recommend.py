"""Print the top book recommendations for one user."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from recommender.data import MIN_RATING, build_database, load_split
from recommender.model import MatrixFactorization


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("user_id", type=int)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    if not (args.out_dir / "model.weights.h5").exists():
        p.error("no trained model found, run train.py first")

    db = build_database(args.data_dir)
    d = load_split(db)
    match = np.flatnonzero(d["user_ids"] == args.user_id)
    if len(match) == 0:
        p.error(f"user {args.user_id} is unknown or has too few liked books")
    user = int(match[0])

    dim = json.loads((args.out_dir / "config.json").read_text())["dim"]
    model = MatrixFactorization(d["n_users"], d["n_books"], dim)
    model((tf.constant([0]), tf.constant([0])))
    model.load_weights(args.out_dir / "model.weights.h5")

    liked = np.concatenate([d["train_book"][d["train_user"] == user],
                            [d["val"][user], d["test"][user]]])
    scores = model.score_all([user])[0]
    scores[liked] = -np.inf

    def title(book):
        return "{} - {}".format(*db.execute(
            "SELECT title, authors FROM books WHERE book_id = ?", (int(book) + 1,)).fetchone())

    print(f"User {args.user_id} recently liked:")
    recent = db.execute("SELECT book_id - 1 FROM ratings WHERE user_id = ? AND rating >= ? "
                        "ORDER BY id DESC LIMIT 5", (args.user_id, MIN_RATING))
    for (book,) in recent.fetchall():
        print("  ", title(book))
    print("Recommended:")
    for n, book in enumerate(np.argsort(-scores)[:args.top], 1):
        print(f"  {n:2d}.", title(book))


if __name__ == "__main__":
    main()
