import unittest

from rag_hybrid_search.bm25 import BM25Index


def build_index() -> BM25Index:
    index = BM25Index()
    index.add("cats", "cats sleep on warm mats and cats purr")
    index.add("dogs", "dogs bark at passing bicycles and dogs run")
    index.add("birds", "birds migrate across continents in winter")
    return index


class BM25IndexTests(unittest.TestCase):
    def test_relevant_document_ranks_first(self):
        results = build_index().search("cats purr", k=3)
        self.assertEqual(results[0][0], "cats")
        self.assertGreater(results[0][1], 0.0)

    def test_rare_term_outweighs_common_term(self):
        index = BM25Index()
        index.add("a", "search search search common")
        index.add("b", "search common")
        index.add("c", "common common common")
        # "search" appears in 2/3 docs, "common" in all: idf must differ.
        self.assertGreater(index._idf("search"), index._idf("common"))

    def test_unknown_terms_return_no_results(self):
        self.assertEqual(build_index().search("quantum entanglement"), [])

    def test_empty_query_and_empty_index(self):
        self.assertEqual(build_index().search(""), [])
        self.assertEqual(BM25Index().search("cats"), [])

    def test_k_larger_than_corpus_returns_all_matches(self):
        results = build_index().search("cats dogs birds", k=100)
        self.assertEqual(len(results), 3)

    def test_duplicate_and_empty_doc_ids_rejected(self):
        index = build_index()
        with self.assertRaises(ValueError):
            index.add("cats", "another document about cats")
        with self.assertRaises(ValueError):
            index.add("", "no id")

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            BM25Index(k1=0)
        with self.assertRaises(ValueError):
            BM25Index(b=1.5)
        with self.assertRaises(ValueError):
            BM25Index(b=-0.1)

    def test_invalid_k_and_unknown_score_doc(self):
        index = build_index()
        with self.assertRaises(ValueError):
            index.search("cats", k=0)
        with self.assertRaises(KeyError):
            index.score("cats", "missing")

    def test_empty_document_is_indexed_but_never_matches(self):
        index = build_index()
        index.add("empty", "")
        self.assertEqual(len(index), 4)
        result_ids = [doc_id for doc_id, _ in index.search("cats dogs birds", k=10)]
        self.assertNotIn("empty", result_ids)


if __name__ == "__main__":
    unittest.main()
