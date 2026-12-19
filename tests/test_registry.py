import tempfile
import unittest

from tinylm.records import prompt
from tinylm.registry import Registry


class RegistryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.registry = Registry(temp.name)

    def test_full_release_round_trip(self):
        store = self.registry
        with self.assertRaisesRegex(ValueError, "No active"):
            store.evaluate()
        first = store.register(epochs=8)["version"]
        self.assertIsNone(store.current()["active"])
        release = store.promote(first)
        self.assertEqual(release["test"], store.evaluate())
        self.assertEqual(release["test"]["tinylm"]["exact_match"], 1.0)
        self.assertEqual(release["test"]["bigram"]["exact_match"], 0.0)
        self.assertEqual(
            store.complete(prompt("checkout", "prod", "timeout")),
            "owner commerce inspect traces notify oncall",
        )
        with self.assertRaisesRegex(ValueError, "No previous"):
            store.rollback()
        second = store.register(seed=41, epochs=12)["version"]
        store.promote(second)
        self.assertEqual(store.promote(second)["previous"], first)
        self.assertEqual(store.rollback()["active"], first)
        self.assertEqual(store.current()["previous"], second)

    def test_bad_release_keeps_active_manifest_even_if_history_is_edited(self):
        store = self.registry
        first = store.register(epochs=8)["version"]
        store.promote(first)
        previous = store.manifest.read_bytes()
        weak = store.register(epochs=1)["version"]
        (store.runs / f"{weak}.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Release blocked"):
            store.promote(weak)
        self.assertEqual(previous, store.manifest.read_bytes())

    def test_broken_checkpoint_and_invalid_id(self):
        store = self.registry
        version = store.register(epochs=1)["version"]
        (store.runs / f"{version}.npz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            store.load(version)
        with self.assertRaisesRegex(ValueError, "Invalid version"):
            store.load("../invalid")

    def test_masking_environment_hides_the_correct_notification_channel(self):
        store = self.registry
        store.promote(store.register(epochs=8)["version"])
        before = store.current()
        scores = store.ablate()
        self.assertEqual(scores["intact"], before["validation"]["tinylm"])
        # Without env, three examples with different labels are indistinguishable.
        self.assertLessEqual(scores["without_env"]["exact_match"], 1 / 3)
        self.assertEqual(before, store.current())
