"""Score two manually identified presentation frames using the paper's pair metrics."""
import argparse
import io
import json
import math
import subprocess


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(path, indices):
    """Decode exact presentation-frame indices, no approximate timestamp seeking."""
    from PIL import Image
    indices = sorted(set(indices))
    require(bool(indices) and all(type(x) is int and x >= 0 for x in indices), 'Bad frame indices')
    # One sequential decoder pass, concatenated PNGs separated using image2pipe -> PPM.
    expr = '+'.join(f'eq(n\\,{n})' for n in indices)
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path),
        '-vf', f'select={expr}', '-vsync', '0', '-frames:v', str(len(indices)),
        '-f', 'image2pipe', '-vcodec', 'ppm', '-threads', '1', '-'])
    stream = io.BytesIO(raw)
    result = {}
    for index in indices:
        require(stream.readline().strip() == b'P6', 'Missing decoded frame')
        width, height = map(int, stream.readline().split())
        require(stream.readline().strip() == b'255', 'Unexpected PPM format')
        pixels = stream.read(width * height * 3)
        require(len(pixels) == width * height * 3, 'Truncated decoded frame')
        result[index] = Image.frombytes('RGB', (width, height), pixels)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--before", type=int, required=True, help="Zero-based observation before occlusion")
    parser.add_argument("--return-frame", type=int, required=True, help="Zero-based observation after return")
    parser.add_argument("--clip-dir", required=True, help="Local LAION CLIP ViT-H/14 model and processor")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    require(0 <= args.before < args.return_frame, "Expected an ordered pair of frame indices")
    import lpips
    import numpy as np
    import torch
    from transformers import CLIPImageProcessor, CLIPModel

    pair = [args.before, args.return_frame]
    frames = extract(args.video, pair)
    images = [frames[i] for i in pair]
    model = CLIPModel.from_pretrained(args.clip_dir, local_files_only=True).float().to(args.device).eval()
    processor = CLIPImageProcessor.from_pretrained(args.clip_dir, local_files_only=True)
    require(model.config.vision_config.hidden_size == 1280 and model.config.vision_config.patch_size == 14,
            "Expected CLIP ViT-H/14")
    net = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(args.device).eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        inputs = processor(images=images, return_tensors="pt").pixel_values.to(args.device)
        features = model.get_image_features(pixel_values=inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        require(features.shape == (2, model.config.projection_dim), "Expected projected image embeddings")
        features = torch.nn.functional.normalize(features.float(), dim=-1)
        tensors = [torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)[None].float()
                   .div(127.5).sub(1).to(args.device) for im in images]
        scores = {"clip_i": float((features[0] * features[1]).sum()), "lpips": float(net(*tensors).item())}
    require(all(math.isfinite(v) for v in scores.values()), "Nonfinite pair score")
    print(json.dumps({"frame_indices": pair, **scores}))


if __name__ == "__main__":
    main()
