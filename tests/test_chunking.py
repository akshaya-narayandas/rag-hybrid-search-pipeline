import unittest

from rag_hybrid_search.chunking import chunk_text


class ChunkTextTests(unittest.TestCase):
    def test_short_document_is_one_chunk(self):
        chunks = chunk_text("doc", "one two three", chunk_size=10, overlap=2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "doc#0")
        self.assertEqual(chunks[0].text, "one two three")
        self.assertEqual((chunks[0].start_word, chunks[0].end_word), (0, 3))

    def test_overlap_shares_boundary_words(self):
        words = " ".join(f"w{i}" for i in range(10))
        chunks = chunk_text("doc", words, chunk_size=4, overlap=1)
        # Windows start at 0, 3, 6; the last window reaches word 10.
        self.assertEqual([c.start_word for c in chunks], [0, 3, 6])
        self.assertEqual(chunks[0].text.split()[-1], chunks[1].text.split()[0])
        self.assertEqual(chunks[-1].end_word, 10)

    def test_zero_overlap_tiles_exactly(self):
        words = " ".join(f"w{i}" for i in range(9))
        chunks = chunk_text("doc", words, chunk_size=3, overlap=0)
        self.assertEqual(len(chunks), 3)
        rejoined = " ".join(c.text for c in chunks)
        self.assertEqual(rejoined, words)

    def test_exact_chunk_size_boundary(self):
        words = " ".join(f"w{i}" for i in range(8))
        chunks = chunk_text("doc", words, chunk_size=4, overlap=0)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(c.end_word - c.start_word == 4 for c in chunks))

    def test_empty_and_whitespace_documents_have_no_chunks(self):
        self.assertEqual(chunk_text("doc", ""), [])
        self.assertEqual(chunk_text("doc", "   \n\t "), [])

    def test_invalid_chunk_size_rejected(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                chunk_text("doc", "some text", chunk_size=bad)

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("doc", "some text", chunk_size=4, overlap=-1)
        with self.assertRaises(ValueError):
            chunk_text("doc", "some text", chunk_size=4, overlap=4)
        with self.assertRaises(ValueError):
            chunk_text("doc", "some text", chunk_size=4, overlap=5)

    def test_empty_doc_id_and_non_string_text_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("", "some text")
        with self.assertRaises(TypeError):
            chunk_text("doc", None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
