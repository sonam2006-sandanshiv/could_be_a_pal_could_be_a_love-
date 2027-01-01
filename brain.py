
import unittest
import tempfile
from pathlib import Path

from memory import MemoryStore
from brain import Brain, WorkingMemory


class TestWorkingMemory(unittest.TestCase):

    def setUp(self):
        self.wm = WorkingMemory(capacity=3)

    def test_capacity_limit(self):
        for i in range(5):
            self.wm.add("user", f"Message {i}")

        self.assertEqual(len(self.wm), 3)
        self.assertEqual(self.wm.get()[0]["content"], "Message 2")

    def test_clear_memory(self):
        self.wm.add("user", "Hello")
        self.wm.clear()

        self.assertEqual(len(self.wm), 0)

    def test_empty_memory(self):
        self.assertEqual(self.wm.get(), [])

    def test_message_order(self):
        self.wm.add("user", "First")
        self.wm.add("assistant", "Second")
        self.wm.add("user", "Third")

        messages = self.wm.get()

        self.assertEqual(messages[0]["content"], "First")
        self.assertEqual(messages[-1]["content"], "Third")

    def test_capacity_one(self):
        wm = WorkingMemory(capacity=1)

        wm.add("user", "Old message")
        wm.add("user", "New message")

        self.assertEqual(len(wm), 1)
        self.assertEqual(wm.get()[0]["content"], "New message")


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

    # MEMORY RECALL

    def test_recall_relevant_memory(self):
        results = self.brain.recall("Tell me about Python")

        self.assertTrue(results)
        self.assertIn("Python", results[0]["text"])

    def test_recall_scores(self):
        results = self.brain.recall_with_scores("AI projects")

        self.assertTrue(results)
        self.assertIn("score", results[0])
        self.assertIn("matched_words", results[0])

    def test_recall_unrelated_query(self):
        results = self.brain.recall("Quantum physics")

        self.assertIsInstance(results, list)

    def test_recall_empty_query(self):
        results = self.brain.recall("")

        self.assertIsInstance(results, list)

    # MEMORY CONSOLIDATION

    def test_consolidation(self):
        saved = self.brain.consolidate([
            "I am learning Java.",
            "I am learning Python programming."
        ])

        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0], "I am learning Java.")

    def test_consolidation_empty_input(self):
        saved = self.brain.consolidate([])

        self.assertEqual(saved, [])

    def test_consolidation_duplicate_input(self):
        saved = self.brain.consolidate([
            "I am learning Java.",
            "I am learning Java."
        ])

        self.assertLessEqual(len(saved), 1)

    # ATTENTION AND CONTEXT

    def test_attention(self):
        results = self.brain.attend(
            "What programming language am I learning?",
            [{"role": "user", "content": "Hello"}]
        )

        self.assertEqual(results[0]["role"], "developer")
        self.assertEqual(results[-1]["role"], "user")

    def test_attention_preserves_conversation(self):
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"}
        ]

        results = self.brain.attend(
            "Tell me about Python",
            conversation
        )

        self.assertEqual(results[-2:], conversation)

    def test_attention_empty_conversation(self):
        results = self.brain.attend(
            "What do you remember about me?",
            []
        )

        self.assertIsInstance(results, list)

    # NEW FEATURE: CONTEXT AWARENESS

    def test_contextual_recall(self):
        query = "Tell me about my programming interests"

        results = self.brain.recall(query)

        self.assertIsInstance(results, list)

    def test_multiple_memory_topics(self):
        python_results = self.brain.recall("Python")
        ai_results = self.brain.recall("AI projects")
        movie_results = self.brain.recall("movies")

        self.assertTrue(python_results)
        self.assertTrue(ai_results)
        self.assertTrue(movie_results)

    def test_new_memory_retrieval(self):
        self.store.remember("I am interested in machine learning.")

        results = self.brain.recall("machine learning")

        self.assertTrue(results)
        self.assertIn("machine learning", results[0]["text"].lower())

    # NEW FEATURE: MEMORY CONSISTENCY

    def test_memory_persistence(self):
        self.store.remember("I want to become an AI engineer.")

        results = self.brain.recall("AI engineer")

        self.assertTrue(results)
        self.assertIn("AI engineer", results[0]["text"])

    def test_recall_does_not_modify_original_memory(self):
        original = "I am learning Python programming."

        self.store.remember(original)
        results = self.brain.recall("Python")

        self.assertTrue(results)
        self.assertIn(original, results[0]["text"])

    # EDGE CASES

    def test_memory_isolation(self):
        self.store.remember("I like machine learning.")

        results = self.brain.recall("machine learning")

        self.assertTrue(results)
        self.assertIn("machine learning", results[0]["text"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
