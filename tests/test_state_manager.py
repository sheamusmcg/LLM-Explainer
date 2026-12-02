import unittest
from unittest.mock import patch

from components import state_manager


class FakeStreamlit:
    def __init__(self, session_state):
        self.session_state = session_state


class GenerationStateTests(unittest.TestCase):
    def test_signature_contains_every_experiment_setting(self):
        signature = state_manager.generation_signature("Hello", "Top-K", 0.7, 20, 0.9, 12)
        self.assertEqual(signature, ("Hello", "Top-K", 0.7, 20, 0.9, 12))

    def test_changed_settings_clear_stale_generation(self):
        session = {
            "generation_signature": ("Old", "Greedy", 1.0, 50, 0.9, 20),
            "generation_history": [{"token": " result"}],
            "generated_text": " result",
        }
        new_signature = ("New", "Greedy", 1.0, 50, 0.9, 20)
        with patch.object(state_manager, "st", FakeStreamlit(session)):
            cleared = state_manager.sync_generation_state(new_signature)
        self.assertTrue(cleared)
        self.assertEqual(session["generation_history"], [])
        self.assertEqual(session["generated_text"], "")
        self.assertEqual(session["generation_signature"], new_signature)

    def test_unchanged_settings_preserve_generation(self):
        signature = ("Same", "Top-P", 1.0, 50, 0.9, 20)
        session = {
            "generation_signature": signature,
            "generation_history": [{"token": " result"}],
            "generated_text": " result",
        }
        with patch.object(state_manager, "st", FakeStreamlit(session)):
            cleared = state_manager.sync_generation_state(signature)
        self.assertFalse(cleared)
        self.assertEqual(len(session["generation_history"]), 1)


if __name__ == "__main__":
    unittest.main()
