import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vismem.cli import CONFIG, load_inputs, planner, read
from vismem.demo import run
from vismem.matched import graph_paths, uniform_ids
from vismem.motion_backend import graph
from vismem.session_memory import Archive, Settings

SCENE = Path(__file__).resolve().parents[1] / "examples/stage.json"


class HarnessTests(unittest.TestCase):
    def test_four_segments(self):
        for policy in ("full", "summary", "no_inspect", "uniform_matched"):
            scene, config, settings = load_inputs(SCENE, policy)
            self.assertEqual(sum(config["segment_retained_frames"]), 480)
            self.assertEqual(settings.inspect, policy != "no_inspect")
            for i, segment in enumerate(scene["segments"]):
                refs = ["end.png"] if i else []
                g = graph(segment["action"], refs, "end.png" if i else None, i, config, Path("segments")/str(i))
                self.assertEqual(graph_paths(g), refs)
                self.assertEqual(g["noise"]["inputs"]["noise_seed"], i)
                self.assertEqual(g["retain"]["inputs"]["expected"], config["segment_retained_frames"][i])

    def test_demo_retrieval_and_binding(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "demo"
            run(out)
            report = read(out / "demo.json")
            self.assertEqual([v["tool"] for v in report["tools"]],
                             ["commit_plan", "search_frames", "inspect_frames", "crop_frame", "commit_plan"])
            self.assertEqual([v["previous_id"] for v in report["tools"]], [None]+[f"offline-{n}" for n in range(1,5)])
            refs = graph_paths(read(out / "segments/02/graph.json"))
            self.assertEqual(refs, report["reference_paths"])
            self.assertEqual(Path(refs[0]), out / "segments/01/last-frame.png")
            archive = Archive(out / "archive")
            crop = archive.get(Path(refs[1]).stem)
            self.assertEqual(archive.get(crop["crop"]["source_frame_id"])["segment"], 0)
            self.assertIn("red square marker", (out/"planner/TIMELINE.md").read_text().lower())
            schedule = [124,119,119,118]
            self.assertEqual(uniform_ids(archive, "s0001-f000118", 2, [], schedule), [])
            ids = uniform_ids(archive, "s0001-f000118", 2, ["whole","crop"], schedule)
            self.assertEqual([x.startswith("crop-") for x in ids], [False, True])
            with self.assertRaises(FileExistsError):
                run(out)

    def test_gemini_model_override(self):
        base = Settings(**read(CONFIG/"memory.json")["full"])
        with patch.dict("os.environ", {"GEMINI_API_KEY": "offline-fixture"}):
            transport, actual = planner("gemini", base, "test-model")
        self.assertEqual(transport.model, actual.model)
        self.assertEqual(actual.model, "test-model")
        self.assertNotEqual(base.model, actual.model)
