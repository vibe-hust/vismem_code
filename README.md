# VisMem: Visual Memory Harness for Long Video Consistency

[Chengsong Qu](https://openreview.net/profile?id=~Chengsong_Qu1)<sup>1</sup> · [Gezhi Zhu](https://github.com/TetuDegit)<sup>1</sup> · [Xuemei Zhou](https://www.cwi.nl/en/people/xuemei-zhou/)<sup>2</sup> · [Teng Long](https://tenglon.github.io/)<sup>3</sup> · [Vincent Tao Hu](https://taohu.me/)<sup>1</sup>

<sup>1</sup> School of Software Engineering, Huazhong University of Science and Technology<br>
<sup>2</sup> Centrum voor Wiskunde en Informatica (CWI) · <sup>3</sup> University of Trento

**[Paper (PDF)](https://vibe-hust.github.io/vismem_page/assets/paper/VisMem.pdf) · [Project page](https://vibe-hust.github.io/vismem_page/) · [Video comparisons](https://vibe-hust.github.io/vismem_page/#comparisons)**

VisMem helps a video generator remember what happened while the camera was looking elsewhere. It pairs a frozen multimodal planner with a frozen video generator. Before each continuation, the planner can look back at frames the generator actually produced, select a useful detail, and specify how that detail should appear in the next shot.

## How VisMem works

![VisMem continuation loop. The endpoint and recent motion go directly to the video generator. The planner reads state and timeline documents, searches archived frames, and sends a prompt and selected visual references to the generator.](docs/figures/continuation-loop.png)

After each segment, VisMem samples 24 frames and records observations in `STATE.md` and `TIMELINE.md`. When the next action calls for an object that has left the frame, the planner can search the archive, inspect the original pixels and crop the relevant region. The generator receives the previous endpoint, recent motion, a new prompt and up to eight additional images. After a context reset, the planner can reopen its records and retrieve the original images again.

**A market-stall revisit.** A vendor weighs leafy greens and turns away to collect a bag. When the camera returns, two images supply different pieces of evidence:

| Previous endpoint | Retrieved detail | Generated return at 24 s |
| --- | --- | --- |
| ![Vendor holding the bag at the end of the preceding clip](docs/figures/market-endpoint.webp) | ![Crop of the scale, metal pan and leafy greens](docs/figures/market-crop.webp) | ![The bag beside the scale with the greens still in the pan](docs/figures/market-vismem-return.webp) |
| Continue the vendor’s current pose. | Recover the scale and greens from the frame at 5.125 s. | The greens are still in the pan. |

[Watch the video and step through the planner’s search, crop and selection.](https://vibe-hust.github.io/vismem_page/#method)

## Quick start

[Generate a video on a GPU](#generate-a-video-on-a-gpu) · [Try the memory loop on a CPU](#try-the-memory-loop-on-a-cpu)

Clone the repository and install VisMem in an active Python 3.10+ environment:

```bash
git clone https://github.com/vibe-hust/vismem_code.git
cd vismem_code
python -m pip install -e .
```

### Generate a video on a GPU

Render the [stage scene](examples/stage.json): a stagehand moves a ladder, the camera turns into the wing, then returns. You need one visible NVIDIA GPU, the renderer and weights, and an exported `GEMINI_API_KEY` with access to Gemini 3.8 Flash. For a first run, complete [GPU setup](#gpu-setup) below. With those prerequisites in place, run:

```bash
python -m vismem generate --scene examples/stage.json \
  --assets "${VISMEM_ASSETS:-$PWD/assets}" --policy full --output runs/stage-full
```

Open `runs/stage-full/video.mp4` for the 20-second, 1344 × 768 video at 24 fps with stereo audio. Use a fresh output directory for each run. Live planning sends observation images to the provider and incurs its usual charges.

### Try the memory loop on a CPU

```bash
python -m vismem check --scene examples/stage.json
python -m vismem demo --output runs/demo
```

`check` builds the four generation graphs for the stage scene. In the separate offline demo, a scripted planner searches for a red marker seen before an opaque screen covered the table. It uses the same archive, tool calls and reference binding as a live run. Pillow is installed with VisMem. No weights or API key are needed.

Open `runs/demo/demo.json` to follow the tool calls. Then compare the two images listed in `runs/demo/segments/02/inputs.json` with their roles in `prompt.txt` in the same directory. The demo ends with a bound generation graph.

## GPU setup

The paper experiments ran on Linux with one generator per GPU, PyTorch 2.10.0+cu130, torchvision 0.25.0+cu130 and PyAV 19.0.2. The generation runner uses POSIX file locks and Unix signals.

**1. Set up the renderer.** Use CUDA-enabled PyTorch and torchvision compatible with your NVIDIA driver, enough GPU and host memory for H3, and a PyAV build with H.264 and AAC encoding. Run these commands from the repository root in your active environment:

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

**2. Install the weights.** The seven files occupy about 71.2 GiB. Allow additional space for the download cache, intermediate latents and videos. The [weight manifest](vismem/configs/weights.json) pins the source revisions and SHA-256 hashes for the [H3 models](https://huggingface.co/Comfy-Org/MiniMax-H3) and [Pika adapters](https://huggingface.co/Pika-Labs/Pika-H3-Flex).

```bash
python -m vismem weights --assets "$VISMEM_ASSETS"
python -m vismem check --scene examples/stage.json --assets "$VISMEM_ASSETS"
```

**3. Configure the planner.** The default planner uses the Gemini Interactions API. If your key is not already in the environment, enter it in Bash:

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
export GEMINI_API_KEY
```

Run the [GPU generation command](#generate-a-video-on-a-gpu) from the repository root.

### Generated files

| Output under `runs/stage-full/` | What it contains |
| --- | --- |
| `video.mp4`, `video-result.json` | Final 1344 × 768 video with stereo audio and its decoded frame count |
| `segments/NN/` | Segment video, retained endpoint, prompt, ordered input hashes, graph and measured denoising forwards |
| `planner/`, `archive/` | Working documents, planning calls, timestamped frame index and images |
| `bound-plans/`, `status.json` | Plans and images sent to the renderer, and run completion status |

The default [generator configuration](vismem/configs/generator.json) uses four seeds (0–3), six denoising forwards per segment and 24 fps. Each continuation inherits a 22-frame video prefix and 18 audio context frames. Trimming the overlap leaves 124, 119, 119 and 118 video frames, for 480 frames in total.

## Run the paper configurations

To write a new scene, copy [stage.json](examples/stage.json). Supply a complete `original_prompt` for the opening, then an `action`, `soundscape` and `music` for each segment. For a revisit test, describe the camera return and leave the state to be recovered from observations. The planner receives each action when it is due.

The [memory configurations](vismem/configs/memory.json) use a 131,072-token managed window with 36,864 reserved tokens and a 32,768-token reply cap.

| `--policy` | What changes |
| --- | --- |
| `full` | The planner keeps state and timeline documents, can inspect the archive and selects its own references. |
| `summary` | A text summary carries memory across windows. The planner can still use images in its active window. |
| `no_inspect` | New observations, documents and caption search remain available. Pixel-returning inspection, crop and comparison tools are disabled. |
| `uniform_matched` | Each segment matches Full’s number and order of whole-image and crop slots. Uniform takes its endpoint and evenly spaced references from its own video. |

For the matched comparison, complete Full first using the same scene and generator settings. Leave its run directory in place so the reference bindings can be verified.

```bash
python -m vismem generate --scene examples/stage.json --assets "$VISMEM_ASSETS" \
  --policy uniform_matched --full-run runs/stage-full --output runs/stage-uniform
```

The planner comparison also uses `--policy full`. Select `--provider qwen` for Qwen3.8-Flash and supply `DASHSCOPE_API_KEY` and your HTTPS `VISMEM_QWEN_BASE_URL` including its compatible-mode API prefix. This adapter sends inline PNGs within the endpoint’s request-size limit. Select `--provider deepseek` for the DeepSeek Flash deployment and supply `DEEPSEEK_API_KEY` with Responses and Files API access.

## Evaluate a revisit

In the paper, reviewers marked a before/return pair on each finished video and judged whether the target reappeared with the state that video had established. The included scorer measures whole-frame similarity on those marked frames using CLIP-I (LAION-2B ViT-H/14) and LPIPS (AlexNet v0.1, full-resolution RGB). See the [results and per-method comparisons](https://vibe-hust.github.io/vismem_page/#results).

Install FFmpeg on your path and supply local Transformers-format CLIP weights and processor files, with AlexNet weights available to torchvision. Replace the illustrative indices below with your own zero-based presentation-frame indices.

```bash
python -m pip install -e '.[evaluation]'
python scripts/score_pair.py --video runs/stage-full/video.mp4 \
  --before 216 --return-frame 430 --clip-dir /path/to/local/clip-vit-h-14 --device cpu
```

To run the local regression tests, use `python -m unittest discover -s tests -v`.

## Citation

```bibtex
@misc{qu2026vismem,
  title  = {VisMem: Visual Memory Harness for Long Video Consistency},
  author = {Chengsong Qu and Gezhi Zhu and Xuemei Zhou and Teng Long and Vincent Tao Hu},
  year   = {2026},
  url    = {https://vibe-hust.github.io/vismem_page/}
}
```
