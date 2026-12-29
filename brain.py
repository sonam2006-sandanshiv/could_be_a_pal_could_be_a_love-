

import unittest
import tempfile
from pathlib import Path

from memory import MemoryStore
from brain import Brain, WorkingMemory, words


class TestWorkingMemory(unittest.TestCase):

    def test_capacity_limit(self):
        wm = WorkingMemory(capacity=3)

        for i in range(5):
            wm.add("user", f"Message {i}")

        self.assertEqual(len(wm), 3)
        self.assertEqual(wm.get()[0]["content"], "Message 2")

    def test_clear_memory(self):
        wm = WorkingMemory()
        wm.add("user", "Hello")

        wm.clear()

        self.assertEqual(len(wm), 0)


class TestBrain(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        db_path = Path(self.temp_dir.name) / "test.sqlite3"

        self.store = MemoryStore(db_path)
        self.brain = Brain(self.store)

        self.store.remember("I am learning Python programming.")
        self.store.remember("I enjoy building AI projects.")
        self.store.remember("I like watching movies.")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_recall_relevant_memory(self):
        results = self.brain.recall("Tell me about Python")

        self.assertTrue(results)
        self.assertIn("Python", results[0]["text"])

    def test_recall_scores(self):
        results = self.brain.recall_with_scores("AI projects")

        self.assertTrue(results)
        self.assertIn("score", results[0])
        self.assertIn("matched_words", results[0])

    def test_consolidation(self):
        saved = self.brain.consolidate([
            "I am learning Java.",
            "I am learning Python programming."
        ])

        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0], "I am learning Java.")

    def test_attention(self):
        results = self.brain.attend(
            "What programming language am I learning?",
            [{"role": "user", "content": "Hello"}]
        )

        self.assertEqual(results[0]["role"], "developer")
        self.assertEqual(results[-1]["role"], "user")


if __name__ == "__main__":
    unittest.main()
