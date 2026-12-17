import unittest

from rag_hybrid_search.search import (
    Document,
    HybridSearchEngine,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)


def build_engine() -> HybridSearchEngine:
    engine = HybridSearchEngine(chunk_size=20, overlap=5)
    engine.add_documents(
        [
            Document("fusion", "reciprocal rank fusion merges keyword and vector rankings"),
            Document("baking", "sourdough bread needs flour water salt and patience"),
            Document("caching", "http cache headers control how long responses stay fresh"),
        ]
    )
    return engine


class FusionTests(unittest.TestCase):
    def test_rrf_rewards_items_ranked_by_both_lists(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
        self.assertEqual({fused[0][0], fused[1][0]}, {"a", "b"})
        self.assertEqual(fused[-1][0], "d")

    def test_rrf_weights_shift_the_winner(self):
        lists = [["a", "b"], ["b", "a"]]
        keyword_heavy = reciprocal_rank_fusion(lists, weights=[10.0, 1.0])
        vector_heavy = reciprocal_rank_fusion(lists, weights=[1.0, 10.0])
        self.assertEqual(keyword_heavy[0][0], "a")
        self.assertEqual(vector_heavy[0][0], "b")

    def test_rrf_empty_lists_and_validation(self):
        self.assertEqual(reciprocal_rank_fusion([[], []]), [])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], rrf_k=0)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], weights=[-1.0])

    def test_weighted_fusion_normalises_scales(self):
        # Raw BM25-style scores dwarf cosine scores; after normalisation
        # the item ranked first by both must win.
        fused = weighted_score_fusion(
            [[("a", 90.0), ("b", 10.0)], [("a", 0.9), ("b", 0.1)]]
        )
        self.assertEqual(fused[0][0], "a")
        self.assertAlmostEqual(fused[0][1], 2.0)

    def test_weighted_fusion_equal_scores_and_validation(self):
        fused = weighted_score_fusion([[("a", 1.0), ("b", 1.0)]])
        self.assertEqual(dict(fused), {"a": 1.0, "b": 1.0})
        with self.assertRaises(ValueError):
            weighted_score_fusion([[("a", 1.0)]], weights=[-1.0])


class HybridSearchEngineTests(unittest.TestCase):
    def test_ingestion_counts_documents_and_chunks(self):
        engine = build_engine()
        self.assertEqual(engine.document_count, 3)
        self.assertEqual(engine.chunk_count, 3)

    def test_all_three_methods_find_the_relevant_document(self):
        engine = build_engine()
        query = "rank fusion keyword vector"
        for method in (
            engine.keyword_search,
            engine.vector_search,
            engine.hybrid_search,
        ):
            results = method(query, k=2)
            self.assertEqual(results[0].doc_id, "fusion")

    def test_weighted_fusion_method_also_works(self):
        results = build_engine().hybrid_search(
            "cache headers fresh", k=2, fusion="weighted"
        )
        self.assertEqual(results[0].doc_id, "caching")

    def test_empty_corpus_and_empty_query(self):
        engine = HybridSearchEngine()
        self.assertEqual(engine.keyword_search("anything"), [])
        self.assertEqual(engine.vector_search("anything"), [])
        self.assertEqual(engine.hybrid_search("anything"), [])
        self.assertEqual(build_engine().hybrid_search(""), [])

    def test_unknown_terms_return_no_keyword_results(self):
        self.assertEqual(build_engine().keyword_search("zzqx wobble"), [])

    def test_k_larger_than_corpus(self):
        results = build_engine().hybrid_search("bread flour", k=50)
        self.assertLessEqual(len(results), 3)
        self.assertEqual(results[0].doc_id, "baking")

    def test_duplicate_document_rejected(self):
        engine = build_engine()
        with self.assertRaises(ValueError):
            engine.add_document(Document("fusion", "duplicate id"))

    def test_empty_document_recorded_but_never_returned(self):
        engine = build_engine()
        created = engine.add_document(Document("blank", "   "))
        self.assertEqual(created, 0)
        self.assertEqual(engine.document_count, 4)
        result_ids = [r.doc_id for r in engine.hybrid_search("bread", k=10)]
        self.assertNotIn("blank", result_ids)
        with self.assertRaises(ValueError):
            engine.add_document(Document("blank", "reuse attempt"))

    def test_long_document_produces_multiple_searchable_chunks(self):
        engine = HybridSearchEngine(chunk_size=5, overlap=1)
        created = engine.add_document(
            Document("long", " ".join(f"word{i}" for i in range(23)))
        )
        self.assertGreater(created, 1)
        results = engine.keyword_search("word22", k=3)
        self.assertEqual(results[0].doc_id, "long")

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            HybridSearchEngine(chunk_size=4, overlap=4)
        with self.assertRaises(ValueError):
            HybridSearchEngine(embedding_dimension=0)
        with self.assertRaises(ValueError):
            HybridSearchEngine(rrf_k=0)

    def test_invalid_search_arguments_rejected(self):
        engine = build_engine()
        with self.assertRaises(ValueError):
            engine.hybrid_search("bread", fusion="magic")
        with self.assertRaises(ValueError):
            engine.hybrid_search("bread", keyword_weight=-1.0)
        with self.assertRaises(ValueError):
            engine.keyword_search("bread", k=0)

    def test_zero_fusion_weights_return_nothing(self):
        results = build_engine().hybrid_search(
            "bread flour", keyword_weight=0.0, vector_weight=0.0
        )
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
