import math
import unittest

from rag_hybrid_search.embeddings import HashingEmbedder, cosine_similarity
from rag_hybrid_search.text import tokenize


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_splits_on_punctuation(self):
        self.assertEqual(
            tokenize("BM25-style, v2!"), ["bm25", "style", "v2"]
        )

    def test_empty_and_punctuation_only(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("... ---"), [])


class HashingEmbedderTests(unittest.TestCase):
    def test_dimension_and_unit_norm(self):
        vector = HashingEmbedder(dimension=64).embed("hybrid search ranking")
        self.assertEqual(len(vector), 64)
        self.assertAlmostEqual(
            math.sqrt(sum(v * v for v in vector)), 1.0, places=9
        )

    def test_deterministic_across_instances(self):
        text = "reciprocal rank fusion"
        self.assertEqual(
            HashingEmbedder(128).embed(text), HashingEmbedder(128).embed(text)
        )

    def test_empty_text_is_zero_vector(self):
        self.assertEqual(HashingEmbedder(16).embed(""), [0.0] * 16)
        self.assertEqual(HashingEmbedder(16).embed("!!!"), [0.0] * 16)

    def test_shared_tokens_are_more_similar_than_unrelated(self):
        embedder = HashingEmbedder(512)
        query = embedder.embed("keyword search ranking")
        close = embedder.embed("keyword search ranking methods")
        far = embedder.embed("postgres index storage engine")
        self.assertGreater(
            cosine_similarity(query, close), cosine_similarity(query, far)
        )

    def test_invalid_dimension_rejected(self):
        for bad in (0, -8):
            with self.assertRaises(ValueError):
                HashingEmbedder(dimension=bad)


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_and_orthogonal_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_zero_vector_similarity_is_zero(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 2.0]), 0.0)

    def test_dimension_mismatch_and_empty_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            cosine_similarity([], [])


if __name__ == "__main__":
    unittest.main()
