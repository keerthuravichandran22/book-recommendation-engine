# Book Recommendation Engine

A collaborative-filtering recommender built with TensorFlow and SQL. It learns from about 4 million "likes" and ranks 10,000 books for each reader.

## Results

Each reader's newest liked book is hidden, and the model has to rank it among all the books that reader has not liked yet. Scores are for 10,000 randomly sampled readers.

| Model | Hit Rate@10 | NDCG@10 |
|---|---|---|
| Popularity baseline (same top books for everyone) | 1.68% | 0.0089 |
| **Matrix factorization (this project)** | **4.78%** | **0.0234** |

The hidden book appears in the top 10 about **2.8 times** as often as with the baseline. The numbers are low in absolute terms because only one book out of roughly 10,000 counts as correct. Full numbers are in [`results.json`](results.json).

## How it works

1. **Data:** ratings are loaded into SQLite. A rating of 4 or 5 counts as a like.
2. **Split (SQL window functions):** for each reader, the newest like is the test book, the one before it is for validation, and the rest is training data. This avoids training on the future of the same reader.
3. **Model:** every reader and book gets a 64-number vector. The score is the dot product of the two vectors plus a bias for the book.
4. **Loss:** in-batch softmax. The liked book must score higher than the other books in the batch, with a correction because popular books show up as negatives more often.
5. **Model selection:** the epoch with the best validation NDCG@10 is kept. The test set is used once, at the end.

## Run it

```bash
pip install -r requirements.txt
python train.py            # downloads the data (about 75 MB), trains and evaluates
python recommend.py 314    # top 10 books for reader 314
python -m pytest           # unit tests
```

Training takes around 15 minutes on a 2-core CPU.

## Project structure

```
recommender/data.py       download, SQLite loading, SQL split
recommender/model.py      TensorFlow model, loss and training step
recommender/evaluate.py   Hit Rate and NDCG over the full catalogue
train.py                  training and comparison with the baseline
recommend.py              recommendations for one reader
tests/                    unit tests
```

## Limitations

- New readers and new books have no learned vector, so they need a fallback such as popular books.
- This is an offline test. It does not show how real users would react; that needs an A/B test.
- Validation scores were still changing slowly at the last epoch, so longer training or tuning may help.

## Data

[goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) by Zygmunt Zając. The data is downloaded by the script and is not included in this repository.
