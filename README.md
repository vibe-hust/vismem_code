# VisMem

**Visual Memory Harness for Long Video Consistency**  
Chengsong Qu, Gezhi Zhu, Xuemei Zhou, Teng Long, and Vincent Tao Hu · [Project page and paper](https://vibe-hust.github.io/vismem_page/)

A stagehand moves a ladder and the camera turns into a side wing. When the camera turns back, the generator needs the ladder's **observed position after the move**. The last frame shows only the wing. An older image can recover the ladder's appearance while also reintroducing its old position.

VisMem addresses this problem between generation segments. It archives frames from the video it actually generated. A multimodal planner can search the archive, inspect an original, crop a detail, or compare a candidate with recorded state changes. It commits a plan that specifies which attributes each image should supply and which to exclude. A frozen Pika H3 Flex renderer receives the prompt, the preceding endpoint and the selected images. The planner maintains its own state and timeline across turns. No model training is required.

## Try the memory loop on a CPU

In an active Python 3.10+ environment, install VisMem and run the offline example. It uses Pillow to create its own sample frames and needs no model weights or API key.

```bash
git clone https://github.com/vibe-hust/vismem_code.git
cd vismem_code
python -m pip install -e .
python -m vismem check --scene examples/stage.json
python -m vismem demo --output runs/demo
```

`check` builds the opening graph and three continuation graphs. The default configuration prints seeds 0–3 and retained frame counts 124, 119, 119 and 118.

`demo` creates two sets of synthetic observations. A scripted planner retrieves the red marker seen before a gray screen covered it. The demo exercises the same session, tool dispatch, Interactions serializer, archive and H3 reference binder used in generation. Open these files to follow that decision:

| File under `runs/demo/` | What to inspect |
| --- | --- |
| `demo.json` | Tool order, chained interaction IDs and the two images bound for the reveal |
| `planner/STATE.md`, `planner/TIMELINE.md` | Working state and timestamped evidence accumulated during the replay |
| `archive/frame-index.json` | Frame IDs, timestamps, captions, paths and pixel hashes |
| `segments/02/prompt.txt`, `segments/02/inputs.json` | Final generator prompt and the ordered endpoint and marker crop |

The demo stops at graph construction. Use a fresh output path for each example.

## Generate the stage scene

The paper experiments ran on Linux with one generator per GPU, PyTorch 2.10.0+cu130, torchvision 0.25.0+cu130 and PyAV 19.0.2. For generation, use CUDA-enabled PyTorch and torchvision compatible with your NVIDIA driver, a PyAV build with H.264 and AAC encoding, and enough GPU and host memory for H3. The generation runner uses POSIX file locking to protect each output directory and a Unix signal to pause between steps.

**1. Install the renderer and its motion-context nodes.** From the activated environment at the repository root:

```bash
export VISMEM_ASSETS="$PWD/assets"
mkdir -p "$VISMEM_ASSETS"
git clone https://github.com/Comfy-Org/ComfyUI.git "$VISMEM_ASSETS/ComfyUI"
git -C "$VISMEM_ASSETS/ComfyUI" checkout 426f5eea52a7ece1dd599fff4cb6cd1f352ddd24
git clone https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context.git "$VISMEM_ASSETS/MotionContext"
git -C "$VISMEM_ASSETS/MotionContext" checkout 518c083d11d80fa5920222ad89889924ee4401c9
python -m pip install -r "$VISMEM_ASSETS/ComfyUI/requirements.txt"
python -m pip install -e '.[generation]'
```

**2. Download and verify the weights.** Seven files occupy about 71.2 GiB. Allow additional room for the Hugging Face cache, intermediate audio/video latents and output. The downloader verifies SHA-256 before installing each file. The manifest lists source revisions, filenames, sizes and hashes for the H3 base models, Qwen visual text encoder, video/audio VAEs and the two Pika adapters. See [weight manifest](vismem/configs/weights.json), [MiniMax H3 assets](https://huggingface.co/Comfy-Org/MiniMax-H3) and [Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex).

```bash
python -m vismem weights --assets "$VISMEM_ASSETS"
python -m vismem check --scene examples/stage.json --assets "$VISMEM_ASSETS"
```

**3. Configure the planner and run.** The default uses Gemini 3.8 Flash through the Gemini Interactions API. Export a key for an account with access to that model and API. Original observation pixels and tool-selected images are sent to the service. A live run incurs the provider's usual charges.

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
export GEMINI_API_KEY
python -m vismem generate --scene examples/stage.json --assets "$VISMEM_ASSETS" \
  --policy full --output runs/stage-full
```

The output is `runs/stage-full/video.mp4`. Check `status.json` for completion and `video-result.json` for decoded frame count and duration. Each `segments/NN/` directory contains the segment MP4, retained endpoint, prompt, graph, ordered image-input hashes and the measured denoising-forward count. The `planner/` directory records the planning session, and `bound-plans/` records what was actually passed to the renderer. These run directories contain original pixels and provider records. Keep them private when using your own inputs.

The renderer uses MotionContext to carry 22 video frames and 18 audio context frames into continuations. The export removes the inherited video prefix. The four raw lengths are 124/141/141/141 frames. The final video has 480 frames at 24 fps, 1344 × 768, with stereo audio. The graph uses six denoising forwards per segment, LCM sampling, and seeds 0/1/2/3. See [generator configuration](vismem/configs/generator.json).

## Change the scene or memory policy

Copy [the stage scene](examples/stage.json) and edit its four segment entries. The opening uses a complete H3 `original_prompt`. Each subsequent `action` describes the current beat. `soundscape` and `music` are handed through to the generator. The planner sees the global task, the current action and observations of the previous action. Optional `state_goal_labels` supply neutral goal headings for state tracking when testing a hidden state. Keep the expected answer out of the return instruction.

The paper settings sample 24 observations per retained segment, including both endpoints. Full uses a managed 131,072-token window, reserves 36,864 tokens and caps replies at 32,768. At a handover it reopens its state and timeline and can retrieve earlier images by archive ID. The four policy configurations are in [memory.json](vismem/configs/memory.json).

| `--policy` | Intervention |
| --- | --- |
| `full` | Persistent state, timeline and on-demand visual retrieval. The planner selects up to eight extra history images. |
| `summary` | Carries a text summary across windows. The planner can use pixels still in its active window. |
| `no_inspect` | Preserves new observations, documents and caption search. Disables the pixel-returning inspection, crop and comparison tools. |
| `uniform_matched` | Matches Full's number and order of extra whole-image and crop slots for each segment. Samples its own history uniformly in time and uses its own preceding endpoint. |

Run Full first for the matched control. Its graph, binding record, ordered image hashes and source scene identify the reference budget. Keep both run directories in their original locations.

```bash
python -m vismem generate --scene examples/stage.json --assets "$VISMEM_ASSETS" \
  --policy uniform_matched --full-run runs/stage-full --output runs/stage-uniform
```

For the planner comparisons, `--provider qwen` uses the Qwen3.8-Flash Responses endpoint and needs `DASHSCOPE_API_KEY` and your HTTPS `VISMEM_QWEN_BASE_URL` including the compatible-mode API prefix. This adapter sends inline PNGs and enforces its request-size limit. `--provider deepseek` uses the DeepSeek Responses and Files APIs and needs `DEEPSEEK_API_KEY` with access to the paper's Flash deployment. Both comparisons use `--policy full`. Model access, provider-side retention and service availability depend on your account.

## Score a before/return frame pair

In the 20-second experiment, reviewers chose frames from each finished video and judged whether the target returned and whether its observed state was preserved. A whole-frame similarity score can remain high when a small object moves or changes state. The included scorer computes the two automatic pair metrics from supplied zero-based presentation-frame indices. It decodes the original frames with FFmpeg, computes cosine similarity of projected LAION CLIP ViT-H/14 embeddings and runs AlexNet LPIPS v0.1 on full-resolution RGB.

With `ffmpeg` on PATH, local Transformers-format LAION-2B ViT-H/14 weights and processor files, and the AlexNet weights available to torchvision, run the following. Replace the illustrative indices with the pair you marked on your video.

```bash
python -m pip install -e '.[evaluation]'
python scripts/score_pair.py --video runs/stage-full/video.mp4 \
  --before 216 --return-frame 430 --clip-dir /path/to/local/clip-vit-h-14 --device cpu
```

The repository ships one authored scene. The project page gives the paper's aggregate comparisons and video examples. For local regression checks, run `python -m unittest discover -s tests -v`.
