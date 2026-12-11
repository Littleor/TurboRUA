import json
import runpy
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[2] / "examples/eval/captain_libero_para.py"
CaPtainPara = runpy.run_path(str(MODULE))["CaPtainPara"]


def config():
    return {
        "source": {},
        "env": [
            dict(
                suite=["libero_goal"],
                task_id=[0],
                trial_id=[0],
                paraphrase=["obj_lexical_addition_deletion"],
                variant=[i],
                instruction=[f"open drawer variant {i}"],
            )
            for i in range(3)
        ],
    }


class CaPtainParaTest(unittest.TestCase):
    def test_paraphrases_share_the_scene_but_never_the_result_directory(self):
        evaluation = CaPtainPara(config())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            evaluation.prepare(output, replicas=2)
            rows = [
                line.split("\t")
                for line in (output / "manifest.tsv").read_text().splitlines()
                if not line.startswith("#")
            ]
            self.assertEqual(len({case["episode"] for case in evaluation.cases}), 3)
            self.assertEqual([row[6:8] for row in rows], [["0", "0"]] * 3)
            self.assertEqual([row[-1] for row in rows], [f"open drawer variant {i}" for i in range(3)])
            sharded = [(output / f"shard-{i}.tsv").read_text().splitlines()[1:] for i in range(2)]
            self.assertEqual(sorted(sum(sharded, [])), sorted("\t".join(row) for row in rows))

    def test_host_success_does_not_require_the_agent_to_call_finish(self):
        evaluation = CaPtainPara(config())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for i, case in enumerate(evaluation.cases[:2]):
                path = output / case["episode"] / "episode_result.json"
                path.parent.mkdir(parents=True)
                path.write_text(
                    json.dumps(
                        dict(
                            suite="libero_goal",
                            task_id=0,
                            seed=0,
                            task=case["env"]["instruction"],
                            host_final_success=i == 0,
                            agent_finished=False,
                            termination_reason="request_cap_exhausted",
                            libero_variant_info=dict(
                                instruction=case["env"]["instruction"], init_state_index_override=0
                            ),
                        )
                    )
                )
            records, summary = evaluation.collect(output)
            self.assertEqual([row["score"] for row in records], [1, 0])
            self.assertEqual(summary["successes"], 1)
            self.assertEqual(summary["score"], 0.5)
            self.assertEqual(summary["missing"], [evaluation.cases[2]["uid"]])
            pending = output / evaluation.cases[2]["episode"] / "episode_result.json"
            pending.parent.mkdir(parents=True)
            pending.write_text('{"suite":')
            self.assertEqual(evaluation.collect(output)[1]["missing"], [evaluation.cases[2]["uid"]])
            first = output / evaluation.cases[0]["episode"] / "episode_result.json"
            result = json.loads(first.read_text())
            result["libero_variant_info"]["instruction"] = "original instruction leaked"
            first.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "instruction or initial state"):
                evaluation.collect(output)


if __name__ == "__main__":
    unittest.main()
