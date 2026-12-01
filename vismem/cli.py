"""Command-line entry points for the released planning and generation loop."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

from .motion_backend import Engine, graph
from .runner import run_session
from .session_memory import Settings, sample_indices


CONFIG = Path(__file__).with_name("configs")


def read(path):
    return json.loads(Path(path).read_bytes())


def load_inputs(scene_path, policy, generator_path=None):
    raw = Path(scene_path).read_bytes()
    scene = json.loads(raw)
    config = read(generator_path or CONFIG / "generator.json")
    if not isinstance(scene.get("case_id"), str) or not scene["case_id"].strip():
        raise ValueError("Give the scene a case_id")
    if not isinstance(scene.get("global_task"), str) or not isinstance(scene.get("task_rules"), dict):
        raise ValueError("Provide a global_task string and a task_rules object")
    retained = config["segment_retained_frames"]
    native = config["segment_raw_frames"]
    if not retained or len(retained) != len(scene["segments"]) or len(retained) != len(native):
        raise ValueError("Scene length must match the generator frame schedules")
    if config["backend"] != "pika" or config["fps"] != 24 or config["seed"] != 0:
        raise ValueError("The paper configuration uses Pika at 24 fps and a zero-based seed sequence")
    for i, (segment, raw_length, length) in enumerate(zip(scene["segments"], native, retained)):
        if type(length) is not int or type(raw_length) is not int or not 24 <= length <= raw_length - (22 if i else 0):
            raise ValueError(f"Invalid frame schedule for segment {i}")
        required = ["action", "action_summary", "soundscape", "music"]
        if i == 0:
            required.append("original_prompt")
        if any(not isinstance(segment.get(k), str) or not segment[k].strip() for k in required):
            raise ValueError(f"Missing or empty segment {i} field, expected {required}")
    # The exact input file identifies the paired Full run for the Uniform control.
    scene["source_sha256"] = hashlib.sha256(raw).hexdigest()
    config["save_ids"] = {str(i): [] for i in range(len(retained))}
    return scene, config, Settings(**read(CONFIG / "memory.json")[policy])


def check_assets(root, *, verify_bytes=False):
    missing = []
    for sub in ("ComfyUI/main.py", "MotionContext/nodes.py"):
        if not (root/sub).is_file():
            missing.append(sub)
    for weight in read(CONFIG / "weights.json"):
        path = root / "models" / weight["path"]
        if not path.is_file() or path.stat().st_size != weight["bytes"]:
            missing.append(str(path.relative_to(root)))
        elif verify_bytes:
            from .matched import digest
            if digest(path) != weight["sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")
    if missing:
        raise ValueError("Missing or wrong-size assets:\n  " + "\n  ".join(missing))


def download_weights(root):
    from huggingface_hub import hf_hub_download
    from .matched import digest
    import shutil
    from tempfile import NamedTemporaryFile

    for w in read(CONFIG / "weights.json"):
        path = root / "models" / w["path"]
        if path.exists():
            if digest(path) != w["sha256"]:
                raise ValueError(f"Existing weight differs: {path}")
            continue
        cached = Path(hf_hub_download(w["repo"], w["file"], revision=w["revision"]))
        if digest(cached) != w["sha256"]:
            raise ValueError(f"Unexpected weight digest: {w['file']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(cached.resolve(), path)
        except FileExistsError:
            if digest(path) != w["sha256"]:
                raise
        except OSError:
            with NamedTemporaryFile(dir=path.parent) as tmp:
                with cached.open("rb") as src:
                    shutil.copyfileobj(src, tmp)
                tmp.flush()
                os.link(tmp.name, path)
        print(path)


def planner(provider, settings, model):
    if provider == "gemini":
        from .session_transport import GeminiSessionTransport
        if not os.environ.get("GEMINI_API_KEY"):
            raise ValueError("Set GEMINI_API_KEY in the environment")
        selected = replace(settings, model=model or settings.model)
        return GeminiSessionTransport(selected.model, selected.max_output_tokens), selected
    from .flash_session_transport import FlashFullBackend
    from .responses_wire import MODELS
    if model and model != MODELS[provider]:
        raise ValueError(f"The {provider} comparison uses {MODELS[provider]}")
    key_name = {"qwen": "DASHSCOPE_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}[provider]
    if not os.environ.get(key_name):
        raise ValueError(f"Set {key_name} in the environment")
    return FlashFullBackend(provider, os.environ[key_name]), replace(settings, model=MODELS[provider])


def generate(args, scene, config, settings):
    from .matched import full_shapes, segment_binding
    import av
    import torch

    root = args.assets.expanduser().resolve()
    out = args.output.expanduser().resolve()
    check_assets(root)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and one visible GPU are required")
    if args.provider != "gemini" and args.policy != "full":
        raise ValueError("The alternate planner comparison uses the full memory policy")
    if bool(args.full_run) != (args.policy == "uniform_matched"):
        raise ValueError("Supply --full-run only for uniform_matched")
    quota = None
    if args.full_run:
        full = args.full_run.resolve()
        previous = read(full / "manifest.json")
        if (previous["generator_config"] != config or previous["method"] != "full"
                or previous["source"] != scene or previous["settings"]["model"] != (args.model or settings.model)):
            raise ValueError("Choose a matching completed Full run for this scene and generator")
        quota = full_shapes(full, scene["case_id"], scene["source_sha256"])
    backend, settings = planner(args.provider, settings, args.model)
    if args.resume:
        if read(out / "status.json")["status"] != "paused":
            raise ValueError("Resume requires a cooperatively paused run in its original directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    os.environ["VISMEM_TIMING_DIR"] = str(out)
    def make_engine(directory):
        engine = Engine(root, directory)
        if quota is not None:
            def check(folder, i):
                own = segment_binding(out, i, args.policy, scene["case_id"], scene["source_sha256"])
                if own["slots"] != quota[str(i)]:
                    raise ValueError("Uniform graph reference slots differ from Full")
            engine.check_binding = check
        return engine
    class Progress:
        def log(self, record):
            print(json.dumps(record), flush=True)
    status = run_session(out, scene, config, backend, make_engine, Progress(),
                         method=args.policy, settings=settings, resume=args.resume,
                         matched_slots=(lambda i: quota[str(i)]) if quota is not None else None)
    print(json.dumps(status, indent=2))
    if status["status"] != "complete":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="VisMem visual memory harness")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run an offline evidence retrieval and planning example")
    demo.add_argument("--output", required=True, type=Path)
    weights = commands.add_parser("weights", help="Download and verify the Pika/H3 weights")
    weights.add_argument("--assets", required=True, type=Path)
    for name in ("check", "generate"):
        p = commands.add_parser(name, help={"check":"Validate a scene and build the generation graphs on CPU", "generate":"Plan and generate a video"}[name])
        p.add_argument("--scene", required=True, type=Path)
        p.add_argument("--generator-config", type=Path)
        p.add_argument("--policy", choices=("full","summary","no_inspect","uniform_matched"), default="full")
        p.add_argument("--assets", type=Path, required=(name == "generate"))
        if name == "generate":
            p.add_argument("--provider", choices=("gemini","qwen","deepseek"), default="gemini")
            p.add_argument("--model", help="Gemini model identifier (paper default comes from the memory configuration)")
            p.add_argument("--output", required=True, type=Path)
            p.add_argument("--full-run", type=Path)
            p.add_argument("--resume", action="store_true", help="Continue a cooperatively paused run in the same output directory")
    args = parser.parse_args()
    if args.command == "weights":
        return download_weights(args.assets.expanduser().resolve())
    if args.command == "demo":
        from .demo import run
        return run(args.output.resolve())
    scene, config, settings = load_inputs(args.scene, args.policy, args.generator_config)
    if args.command == "generate":
        return generate(args, scene, config, settings)
    if args.assets:
        check_assets(args.assets.expanduser().resolve(), verify_bytes=True)
    for i, seg in enumerate(scene["segments"]):
        anchor = str(Path("segments") / f"{i-1:02d}" / "last-frame.png") if i else None
        g = graph(seg.get("original_prompt", seg["action"]), [anchor] if anchor else [], anchor, i, config, Path("segments") / f"{i:02d}")
        assert g["noise"]["inputs"]["noise_seed"] == i
        print(f"S{i+1}: {g['conditioning']['class_type']}, seed {i}, "
              f"{config['segment_retained_frames'][i]} delivered frames, {len(sample_indices(24, config['segment_retained_frames'][i]))} observations")
