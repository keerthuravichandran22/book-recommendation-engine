import sqlite3

import numpy as np
import tensorflow as tf

from recommender.data import load_split
from recommender.evaluate import evaluate, seen_books
from recommender.model import ranking_loss


def make_db():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE books (book_id INTEGER PRIMARY KEY, title TEXT, authors TEXT)")
    db.execute("CREATE TABLE ratings (id INTEGER PRIMARY KEY, user_id INT, book_id INT, rating INT)")
    db.executemany("INSERT INTO books VALUES (?, 't', 'a')", [(i,) for i in range(1, 7)])
    rows = [(7, b, 5) for b in (1, 2, 3, 4, 5)] + [(7, 6, 1)] + [(8, 1, 5)]
    db.executemany("INSERT INTO ratings (user_id, book_id, rating) VALUES (?, ?, ?)", rows)
    return db


def test_split_holds_out_newest_likes():
    d = load_split(make_db())
    assert d["n_users"] == 1 and d["user_ids"].tolist() == [7]  # user 8 has too few likes
    assert d["test"].tolist() == [4] and d["val"].tolist() == [3]
    assert sorted(d["train_book"].tolist()) == [0, 1, 2]        # the 1-star book is not a like


def test_seen_books_groups_by_user():
    seen = seen_books(np.array([1, 0, 1]), np.array([5, 2, 6]), 3)
    assert [s.tolist() for s in seen] == [[2], [5, 6], []]


def test_metrics_ignore_seen_books():
    scores = np.array([[9.0, 8.0, 7.0, 1.0]])
    seen = [np.array([0])]
    result = evaluate(lambda u: scores, np.array([2]), seen, np.array([0]), k=2)
    assert result["hit_rate@2"] == 1.0
    assert np.isclose(result["ndcg@2"], 1 / np.log2(3))


def test_loss_is_lower_for_correct_ranking():
    books, pop = tf.constant([0, 1]), tf.zeros(2)
    good = ranking_loss(tf.constant([[5.0, 0.0], [0.0, 5.0]]), books, pop)
    bad = ranking_loss(tf.constant([[0.0, 5.0], [5.0, 0.0]]), books, pop)
    assert good < bad
