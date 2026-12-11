import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("libero_subset", ROOT / "examples/eval/libero_subset.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LiberoSubsetTest(unittest.TestCase):
    def test_fixed_panel_extends_all_160_episodes(self):
        source = ROOT / "turborua/envs/libero/configs/subset_160.json"
        old = json.loads(source.read_text())
        panel = module.LiberoSubsetBuilder(source).build()
        self.assertEqual(panel, json.loads((source.parent / "subset_400.json").read_text()))
        self.assertEqual(sum(len(g["trial_id"]) for g in panel["env"]), 400)
        for before, after in zip(old["env"], panel["env"]):
            expected = 16 if after["suite"] == ["libero_10"] else 8
            self.assertEqual(after["trial_id"][:4], before["trial_id"])
            self.assertEqual(len(set(after["trial_id"])), expected)
            self.assertTrue(set(after["trial_id"]) <= set(range(50)))
        self.assertEqual(panel, module.LiberoSubsetBuilder(source).build())
        self.assertNotEqual(panel["env"], module.LiberoSubsetBuilder(source, seed=43).build()["env"])


if __name__ == "__main__":
    unittest.main()
