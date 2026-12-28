"""Collaborative filtering: one learned vector per user and one per book."""
import numpy as np
import tensorflow as tf


class MatrixFactorization(tf.keras.Model):
    """Score(user, book) = user_vector . book_vector + book_bias"""

    def __init__(self, n_users, n_books, dim=64):
        super().__init__()
        init = tf.keras.initializers.RandomNormal(stddev=0.05)
        self.user_vec = tf.keras.layers.Embedding(n_users, dim, embeddings_initializer=init)
        self.book_vec = tf.keras.layers.Embedding(n_books, dim, embeddings_initializer=init)
        self.book_bias = tf.keras.layers.Embedding(n_books, 1, embeddings_initializer="zeros")

    def call(self, inputs):
        """Score every user in the batch against every book in the batch."""
        users, books = inputs
        return (tf.matmul(self.user_vec(users), self.book_vec(books), transpose_b=True)
                + tf.transpose(self.book_bias(books)))

    def score_all(self, users):
        """Scores of the given users for all books, as a NumPy array."""
        return self((tf.constant(users), tf.range(self.book_vec.input_dim))).numpy()


def ranking_loss(scores, books, log_popularity):
    """In-batch softmax: a user's liked book must outrank the other books in the batch.

    Popular books turn up as negatives more often, so their log frequency is
    subtracted. Copies of the user's own liked book are masked out as negatives.
    """
    scores = scores - tf.gather(log_popularity, books)[None, :]
    same_book = tf.equal(books[:, None], books[None, :])
    duplicates = tf.logical_and(same_book, ~tf.eye(tf.shape(books)[0], dtype=tf.bool))
    scores = tf.where(duplicates, -1e9, scores)
    return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=tf.range(tf.shape(books)[0]), logits=scores))


def make_train_step(model, optimizer, log_popularity, l2):
    @tf.function(reduce_retracing=True)
    def step(users, books):
        with tf.GradientTape() as tape:
            loss = ranking_loss(model((users, books)), books, log_popularity)
            reg = (tf.reduce_mean(tf.reduce_sum(model.user_vec(users) ** 2, 1))
                   + tf.reduce_mean(tf.reduce_sum(model.book_vec(books) ** 2, 1)))
            total = loss + l2 * reg
        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    return step


def log_popularity(train_book, n_books):
    counts = np.bincount(train_book, minlength=n_books) + 1.0
    return tf.constant(np.log(counts / counts.sum()), dtype=tf.float32)
