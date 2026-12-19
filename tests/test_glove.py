import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.train import LABEL_NAMES, load_glove_embeddings


class GloveEmbeddingTest(unittest.TestCase):
    def test_loads_vocabulary_and_label_vectors_and_uses_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            glove = root / "tiny-glove.txt"
            words = ["hello", *LABEL_NAMES]
            with glove.open("w", encoding="utf-8") as file:
                for index, word in enumerate(words):
                    vector = " ".join([str(index + 1)] * 4)
                    file.write(f"{word} {vector}\n")

            vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2}
            embeddings, label_vectors = load_glove_embeddings(
                glove, vocab, LABEL_NAMES, root / "cache", embedding_dim=4
            )
            cached_embeddings, cached_labels = load_glove_embeddings(
                glove, vocab, LABEL_NAMES, root / "cache", embedding_dim=4
            )

        self.assertEqual(embeddings.shape, (3, 4))
        self.assertEqual(label_vectors.shape, (len(LABEL_NAMES), 4))
        self.assertTrue(np.all(embeddings[0] == 0))
        self.assertTrue(np.array_equal(embeddings, cached_embeddings))
        self.assertTrue(np.array_equal(label_vectors, cached_labels))

    def test_errors_when_a_label_vector_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            glove = root / "tiny-glove.txt"
            glove.write_text("hello 0.1 0.2\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "emotion labels"):
                load_glove_embeddings(
                    glove,
                    {"[PAD]": 0, "[UNK]": 1},
                    LABEL_NAMES,
                    root / "cache",
                    embedding_dim=2,
                )


if __name__ == "__main__":
    unittest.main()
