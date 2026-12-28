"""Train the recommender and compare it with a popularity baseline."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from recommender.data import build_database, download, load_split
from recommender.evaluate import evaluate, seen_books
from recommender.model import MatrixFactorization, log_popularity, make_train_step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--l2", type=float, default=0.01)
    p.add_argument("--eval-users", type=int, default=10000, help="users sampled for evaluation")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    download(args.data_dir)
    d = load_split(build_database(args.data_dir))
    users, books = d["train_user"], d["train_book"]
    print(f"{d['n_users']:,} users, {d['n_books']:,} books, {len(users):,} training likes")

    model = MatrixFactorization(d["n_users"], d["n_books"], args.dim)
    model((tf.constant([0]), tf.constant([0])))  # create the weights
    step = make_train_step(model, tf.keras.optimizers.Adam(args.lr),
                           log_popularity(books, d["n_books"]), args.l2)

    seen = seen_books(users, books, d["n_users"])
    sample = rng.choice(d["n_users"], min(args.eval_users, d["n_users"]), replace=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = args.out_dir / "model.weights.h5"

    best, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        start, losses = time.time(), []
        order = rng.permutation(len(users))
        for i in range(0, len(order) - args.batch_size + 1, args.batch_size):
            idx = order[i:i + args.batch_size]
            losses.append(step(tf.constant(users[idx]), tf.constant(books[idx])))
        val = evaluate(model.score_all, d["val"], seen, sample)
        print(f"epoch {epoch:2d}  loss {np.mean(losses):.3f}  val {val}  {time.time() - start:.0f}s",
              flush=True)
        if val["ndcg@10"] > best:   # keep the best epoch, chosen on validation only
            best, best_epoch = val["ndcg@10"], epoch
            model.save_weights(weights)

    # Test once, with the validation book added to what the user has already seen.
    model.load_weights(weights)
    seen = [np.append(s, d["val"][u]) for u, s in enumerate(seen)]
    popularity = np.bincount(books, minlength=d["n_books"]).astype(np.float32)
    results = {
        "n_users": d["n_users"], "n_books": d["n_books"], "n_train_likes": len(users),
        "n_eval_users": len(sample), "best_epoch": best_epoch,
        "popularity_baseline": evaluate(lambda u: np.tile(popularity, (len(u), 1)),
                                        d["test"], seen, sample),
        "matrix_factorization": evaluate(model.score_all, d["test"], seen, sample),
    }
    (args.out_dir / "config.json").write_text(json.dumps({"dim": args.dim}))
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
