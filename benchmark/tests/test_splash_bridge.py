import unittest

from splash_bridge import idle_snapshot


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.metrics = """
splash_ready 1
splash_frontend_active 0
splash_transport_pending 0
splash_scheduler_queued 0
splash_scheduler_prefilling 0
splash_scheduler_decoding 0
"""

    def test_idle_only(self):
        self.assertEqual(idle_snapshot("node", "lmstudio", self.metrics)["Running"], [])
        for field in (
            "queued",
            "prefilling",
            "decoding",
            "frontend_active",
            "transport_pending",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                idle_snapshot(
                    "node",
                    "lmstudio",
                    self.metrics.replace(field + " 0", field + " 1"),
                )

    def test_no_assumption_on_missing_metrics(self):
        with self.assertRaises(KeyError):
            idle_snapshot("node", "lmstudio", "splash_ready 1")
        with self.assertRaises(ValueError):
            idle_snapshot(
                "node", "lmstudio", self.metrics.replace("ready 1", "ready 0")
            )
