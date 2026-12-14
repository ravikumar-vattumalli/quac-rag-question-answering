import unittest
from rag import run, retrieve, ROOT


class PipelineTest(unittest.TestCase):
    def test_dialogue(self):
        rows = [dict(turn=i, context="The river flows north.", question="Which way?",
                     title="River", section="Course", references=["SECRET"], gold_unanswerable=False)
                for i in [0, 1, 0]]
        replies = iter(["North.", "unanswerable.", "No, there is no information provided about it."])
        results = list(run(rows, lambda _: next(replies), (ROOT / "prompt.txt").read_text(), 2))
        self.assertIn("North.", results[1]["prompt"])
        self.assertEqual(results[1]["answer"], "Unanswerable")
        self.assertTrue(results[1]["predicted_unanswerable"])
        self.assertFalse(results[0]["predicted_unanswerable"])
        self.assertEqual(results[2]["history"], [])
        self.assertTrue(results[2]["predicted_unanswerable"])
        self.assertTrue(all("SECRET" not in r["prompt"] for r in results))

    def test_retrieval(self):
        hits = retrieve("water " * 160 + "mountain", "Where is the mountain?", [], 1)
        self.assertEqual(len(hits), 1)
        self.assertIn("mountain", hits[0]["text"])


if __name__ == "__main__":
    unittest.main()
