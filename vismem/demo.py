"""An offline replay through the same tool loop and reference binder as generation."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

from .cli import CONFIG, read
from .matched import graph_paths
from .motion_backend import graph
from .runner import bind_motion_prompt, planner_system
from .session_memory import Archive, PREFIX, Session, Settings, digest, image_ids, sample_indices, write_json
from .session_transport import GeminiSessionTransport


class ScriptedPlanner:
    """Answer the Interactions request locally. No inference or video synthesis."""
    def __init__(self):
        self.calls = []
        self.lookup_id = None

    def request(self, prompt, images, schema):
        envelope = json.loads(prompt[len(PREFIX):])
        observation = next(json.loads(part["text"]) for msg in reversed(envelope["contents"])
                           for part in msg["parts"] if part.get("text", "").startswith('{"newly_observed_frames"'))
        segment = observation["next_segment"]
        frames = observation["newly_observed_frames"]
        steps = [call["tool"] for call in self.calls if call["segment"] == segment]
        seen = set(image_ids(envelope["contents"]))
        name = "commit_plan"
        if segment == 2 and not steps:
            name, args = "search_frames", {"query": "marker", "limit": 1}
        elif segment == 2 and steps == ["search_frames"]:
            result = next(p["functionResponse"]["response"] for m in reversed(envelope["contents"])
                          for p in m["parts"] if p.get("functionResponse", {}).get("name") == "search_frames")
            self.lookup_id = result["frames"][0]["id"]
            name, args = "inspect_frames", {"frame_ids": [self.lookup_id], "force_reload": True}
        elif segment == 2 and steps[-1] == "inspect_frames":
            assert self.lookup_id in seen
            name, args = "crop_frame", {"frame_id": self.lookup_id, "box": [.25, .25, .75, .75],
                                        "purpose": "Inspect the marker surface", "excluded_content": "Table edges"}
        else:
            caption = "A red square marker rests on a table." if segment == 1 else "An opaque gray screen covers the table."
            refs = []
            if segment == 2:
                crop_id, = [fid for fid in seen if fid.startswith("crop-")]
                refs = [dict(frame_id=crop_id, attributes="Red square face.", excluded_attributes="Earlier placement.",
                             selection_reason="Surface visible before occlusion.", state_compatibility="Use the visible color and shape.",
                             state_checks=[])]
            args = dict(observations=caption, captions=[dict(frame_id=f["id"], caption=caption) for f in frames],
                        references=refs, render_description=observation["next_action"], action_summary=observation["next_action"],
                        state_notes=caption, state_updates={"facts": [], "goals": [], "conflicts": []},
                        timeline_updates=[dict(start_seconds=frames[0]["time_seconds"], end_seconds=frames[-1]["time_seconds"],
                                               event=caption, state=caption, uncertainty="Observed at sampled frames.",
                                               evidence_ids=[frames[0]["id"]], supersedes=[], state_changes=[])],
                        generation_constraints=[])
        def answer(endpoint, wire):
            if endpoint == "countTokens":
                return {"totalTokens": 100}
            assert endpoint == "interactions"
            n = len(self.calls) + 1
            self.calls.append(dict(segment=segment, tool=name, previous_id=wire.get("previous_interaction_id")))
            return dict(id=f"offline-{n}", status="requires_action", usage={"total_input_tokens": 100, "total_tokens": 200},
                        steps=[dict(type="function_call", id=f"tool-{n}", name=name, arguments=args)])
        return GeminiSessionTransport(sender=answer).request(prompt, images, schema)


def run(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive = Archive(output / "archive")
    api = ScriptedPlanner()
    session = Session(output / "planner", archive, api, Settings(**read(CONFIG / "memory.json")["full"]),
                      global_task={"description": "Observe the table across an occlusion."}, system_prompt=planner_system("pika"))
    config = read(CONFIG / "generator.json")
    actions = ["Slide the opaque screen in front of the table.", "Slide the screen aside and reveal the tabletop."]
    for i, action in enumerate(actions):
        directory = archive.root / "images" / f"{i:02d}"
        directory.mkdir(parents=True)
        count = config["segment_retained_frames"][i]
        start = sum(config["segment_retained_frames"][:i])
        frames = []
        for index in sample_indices(24, count):
            path = directory / f"s{i:04d}-f{index:06d}.png"
            pixels = Image.new("RGB", (96, 64), "#c19a72" if i == 0 else "#888888")
            if i == 0:
                ImageDraw.Draw(pixels).rectangle((35, 20, 60, 43), fill="#b91c1c")
            pixels.save(path)
            frames.append(dict(id=path.stem, path=str(path), segment=i, frame=index, sha256=digest(path),
                               time_seconds=(start+index)/24))
        plan = session.plan(i+1, frames, action, observed_goal="Show the tabletop." if i == 0 else actions[0])
        endpoint = output / "segments" / f"{i:02d}" / "last-frame.png"
        endpoint.parent.mkdir(parents=True, exist_ok=True)
        endpoint.write_bytes(Path(frames[-1]["path"]).read_bytes())
        segment = {"action": action, "action_summary": action, "soundscape": "A quiet room.", "music": "None."}
        prompt, refs = bind_motion_prompt(plan, archive, endpoint, frames[-1]["id"], segment, i+1, config)
        folder = output / "segments" / f"{i+1:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        built = graph(prompt, refs, endpoint, i+1, config, folder)
        assert graph_paths(built) == refs
        write_json(folder / "graph.json", built)
        write_json(folder / "inputs.json", [{"path": p, "sha256": digest(p)} for p in refs])
        (folder / "prompt.txt").write_text(prompt)
    report = {"kind": "synthetic offline planning example", "original_frames": 48,
              "tools": api.calls, "reference_paths": refs}
    write_json(output / "demo.json", report)
    print(json.dumps(report, indent=2))
