"""Download the ratings, load them into SQLite and split them with SQL."""
import csv
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
MIN_RATING = 4       # a rating of 4 or 5 counts as "liked"
MIN_LIKES = 5        # skip users with too little history


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ratings.csv", "books.csv"):
        path = data_dir / name
        if not path.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(BASE_URL + name, path)


def build_database(data_dir: Path) -> sqlite3.Connection:
    """Load the CSV files into SQLite. The file order of ratings is the time order."""
    db = sqlite3.connect(data_dir / "books.db")
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'ratings'").fetchone()
    if exists:
        return db
    with db:  # one transaction, so a failed load leaves no half-filled table
        db.execute("CREATE TABLE books (book_id INTEGER PRIMARY KEY, title TEXT, authors TEXT)")
        db.execute("CREATE TABLE ratings (id INTEGER PRIMARY KEY, user_id INT, book_id INT, rating INT)")
        with open(data_dir / "books.csv", encoding="utf-8") as f:
            db.executemany("INSERT INTO books VALUES (?, ?, ?)",
                           ((r["book_id"], r["title"], r["authors"]) for r in csv.DictReader(f)))
        with open(data_dir / "ratings.csv", encoding="utf-8") as f:
            rows = csv.reader(f)
            next(rows)
            db.executemany("INSERT INTO ratings (user_id, book_id, rating) VALUES (?, ?, ?)", rows)
    return db


SPLIT_SQL = """
WITH likes AS (
    SELECT user_id, book_id,
           ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY id DESC) AS recency,
           COUNT(*)     OVER (PARTITION BY user_id)                  AS n_likes
    FROM ratings
    WHERE rating >= ?
)
SELECT DENSE_RANK() OVER (ORDER BY user_id) - 1 AS user_index,
       user_id, book_id - 1 AS book_index, recency
FROM likes
WHERE n_likes >= ?
"""


def load_split(db: sqlite3.Connection, min_rating=MIN_RATING, min_likes=MIN_LIKES) -> dict:
    """Leave-last-two-out split.

    Each user's newest like is the test item, the one before it is the validation
    item, and everything older is training data.
    """
    rows = np.array(db.execute(SPLIT_SQL, (min_rating, min_likes)).fetchall(), dtype=np.int32)
    user, user_id, book, recency = rows.T
    n_users = int(user.max()) + 1

    def held_out(k):
        items = np.empty(n_users, dtype=np.int32)
        mask = recency == k
        items[user[mask]] = book[mask]
        return items

    ids = np.empty(n_users, dtype=np.int32)
    ids[user] = user_id
    train = recency > 2
    n_books = db.execute("SELECT MAX(book_id) FROM books").fetchone()[0]
    return {"train_user": user[train], "train_book": book[train],
            "val": held_out(2), "test": held_out(1),
            "user_ids": ids, "n_users": n_users, "n_books": n_books}
