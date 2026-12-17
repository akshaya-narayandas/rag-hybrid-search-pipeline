import unittest

from rag_hybrid_search.evaluate import (
    LabelledQuestion,
    evaluate,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from rag_hybrid_search.sample_data import SAMPLE_DOCUMENTS, SAMPLE_QUESTIONS
from rag_hybrid_search.search import Document, HybridSearchEngine


class RecallAtKTests(unittest.TestCase):
    def test_perfect_and_partial_recall(self):
        self.assertEqual(recall_at_k(["a", "b", "c"], {"a", "b"}, k=2), 1.0)
        self.assertEqual(recall_at_k(["a", "b", "c"], {"a", "c"}, k=2), 0.5)
        self.assertEqual(recall_at_k(["a", "b"], {"z"}, k=2), 0.0)

    def test_k_beyond_ranking_length(self):
        self.assertEqual(recall_at_k(["a"], {"a", "b"}, k=100), 0.5)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            recall_at_k(["a"], {"a"}, k=0)
        with self.assertRaises(ValueError):
            recall_at_k(["a"], set(), k=1)


class ReciprocalRankTests(unittest.TestCase):
    def test_first_relevant_position(self):
        self.assertEqual(reciprocal_rank(["a", "b"], {"a"}), 1.0)
        self.assertEqual(reciprocal_rank(["a", "b"], {"b"}), 0.5)
        self.assertEqual(reciprocal_rank(["a", "b"], {"z"}), 0.0)

    def test_mean_reciprocal_rank(self):
        mrr = mean_reciprocal_rank(
            [["a", "b"], ["x", "a"]], [{"a"}, {"a"}]
        )
        self.assertAlmostEqual(mrr, 0.75)

    def test_mrr_validation(self):
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([["a"]], [])
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([], [])


class EvaluateTests(unittest.TestCase):
    def test_evaluate_on_sample_data(self):
        engine = HybridSearchEngine(chunk_size=40, overlap=10)
        engine.add_documents(SAMPLE_DOCUMENTS)
        result = evaluate(engine, SAMPLE_QUESTIONS, k=5, method="hybrid")
        self.assertEqual(result.question_count, len(SAMPLE_QUESTIONS))
        self.assertGreater(result.recall_at_k, 0.5)
        self.assertGreater(result.mrr, 0.5)
        self.assertLessEqual(result.recall_at_k, 1.0)
        self.assertLessEqual(result.mrr, 1.0)

    def test_evaluate_deduplicates_chunks_to_documents(self):
        engine = HybridSearchEngine(chunk_size=3, overlap=0)
        engine.add_document(Document("target", "alpha beta gamma delta epsilon"))
        engine.add_document(Document("other", "zeta eta theta iota kappa"))
        questions = [LabelledQuestion("alpha beta", frozenset({"target"}))]
        result = evaluate(engine, questions, k=1, method="keyword")
        self.assertEqual(result.recall_at_k, 1.0)
        self.assertEqual(result.mrr, 1.0)

    def test_evaluate_validation(self):
        engine = HybridSearchEngine()
        question = LabelledQuestion("q", frozenset({"a"}))
        with self.assertRaises(ValueError):
            evaluate(engine, [], k=5)
        with self.assertRaises(ValueError):
            evaluate(engine, [question], k=0)
        with self.assertRaises(ValueError):
            evaluate(engine, [question], method="magic")


if __name__ == "__main__":
    unittest.main()
