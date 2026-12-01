"""Pika's six-forward Comfy recipe with historical references and a latent first-frame guide.

Uses the same quantized base, adapter strength and sampling nodes as the Pika
baseline comparison. GPU qualification is required before promoting its output.
"""
import hashlib
import json
from pathlib import Path
import sys

SIGMAS = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]
ADAPTERS = {
    'fl2va': ('pika_h3_flex_fl2va_comfy_bf16.safetensors', '68783e6447696ec365d13c0554941e070bee4cfea13c37da52498ec4f9a53f89'),
    'ref2va': ('pika_h3_flex_ref2va_comfy_bf16.safetensors', 'e4d058fbd027377b925a0ee607b514ddd9037873fee3afa05d73b302e6f7f8e1'),
}


class FreshNoise:
    """Distinct candidate cache key without changing the seeded noise object.

    Independent videos may have identical openings and seeds. Reuse loaders,
    but perform the full measured sampling budget for each requested clip.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'noise': ('NOISE',), 'request_id': ('STRING',)}}

    RETURN_TYPES = ('NOISE',)
    FUNCTION = 'run'
    CATEGORY = 'memory/pika'

    def run(self, noise, request_id):
        return (noise,)


def recipe():
    return {'reference_scheduler_points': 7, 'reference_denoising_forwards': 6,
            'reference_adapter': 'models/loras/' + ADAPTERS['ref2va'][0],
            'reference_adapter_sha256': ADAPTERS['ref2va'][1],
            'reference_adapter_revision': '3ff166447d5edb1406107ab8370c42000ce173e4',
            'reference_adapter_alpha': 128, 'reference_adapter_scale': 1.0,
            'reference_lora_mode': 'comfy', 'reference_attention': 'comfy-default',
            'reference_sol_fusions': False, 'pika_sigmas': SIGMAS,
            'pika_sampler': 'lcm', 'base_denoising_forwards': 6,
            'model_precision': 'INT8 convrot base + BF16 Pika LoRA'}


def graph(prompt, references, first_frame, index, config, folder):
    """Build one segment; the prior ending frame is a guide, not an export splice."""
    if any(config.get(k) != v for k, v in recipe().items()):
        raise ValueError('Pika sampling recipe must match the six-forward comparison.')
    if index and (not first_frame or not references or str(first_frame) != str(references[0])):
        raise ValueError('Pika continuation requires the verified ending frame as reference zero and keyframe.')
    asset_opening = not index and bool(references) and config.get('asset_guided_opening', False)
    if not index and (first_frame or (references and not asset_opening)):
        raise ValueError('The text-only opening cannot contain references.')
    limit=9
    if len(references) > limit:
        raise ValueError(f'At most {limit} image references are supported for this configuration.')
    def node(kind, **inputs):
        return {'class_type': kind, 'inputs': inputs}
    task = 'ref2va' if index or asset_opening else 'fl2va'
    g = {
        'model': node('UNETLoader', unet_name=f'minimax_h3_{task}_pruned_int8_convrot.safetensors', weight_dtype='default'),
        'clip': node('CLIPLoader', clip_name='qwen3vl_32b_minimax_h3_int8_convrot.safetensors', type='minimax', device='default'),
        'vae': node('VAELoader', vae_name='minimax_h3_video_vae_int8_convrot.safetensors'),
        'audio_vae': node('VAELoader', vae_name='minimax_h3_audio_vae_fp32.safetensors'),
        'pika_lora': node('LoraLoaderModelOnly', model=['model', 0], lora_name=ADAPTERS[task][0], strength_model=1.0),
        'shift': node('MiniMaxH3SigmaShift', model=['pika_lora', 0], shift_video=12.0, shift_audio=3.0),
        'sampler': node('KSamplerSelect', sampler_name='lcm'),
        'sigmas': node('PikaMemorySigmas'),
        'noise': node('RandomNoise', noise_seed=config['seed'] + index),
        'fresh_noise': node('PikaMemoryFreshNoise', noise=['noise', 0], request_id=str(Path(folder).resolve())),
    }
    args = dict(clip=['clip', 0], vae=['vae', 0], prompt=prompt,
                width=config['width'], height=config['height'], length=124)
    if index or asset_opening:
        args.update(audio_vae=['audio_vae', 0], ref_image_size='match')
        opening_policy = config.get('pika_opening_reference', 'latent-and-guide')
        if opening_policy not in ('latent-and-guide', 'text-and-guide'):
            raise ValueError('Unknown Pika opening reference policy.')
        if index and len(references) == 1 and opening_policy == 'text-and-guide':
            # Native Comfy supports image-to-text conditioning without reference
            # VAE latents. The separate AddGuide still anchors frame zero.
            # Historical retrieval shots keep their normal latent references.
            args.pop('vae')
        for i, path in enumerate(references):
            name = f'reference_{i}'
            g[name] = node('PikaMemoryImage', path=str(path))
            # Comfy V3 autogrow sockets require the group-qualified graph key.
            args[f'ref_images.ref_image_{i}'] = [name, 0]
        g['conditioning'] = node('MiniMaxH3ReferenceToVideo', **args)
        if index:
            g['first_frame'] = node('MiniMaxH3AddGuide', positive=['conditioning', 0],
                                   latent=['conditioning', 1], vae=['vae', 0], image=['reference_0', 0], frame_idx=0)
        positive = ['first_frame', 0] if index else ['conditioning', 0]
    else:
        g['conditioning'] = node('MiniMaxH3ImageToVideo', **args)
        positive = ['conditioning', 0]
    g.update(
        guider=node('BasicGuider', model=['shift', 0], conditioning=positive),
        sample=node('SamplerCustomAdvanced', noise=['fresh_noise', 0], guider=['guider', 0], sampler=['sampler', 0], sigmas=['sigmas', 0], latent_image=['conditioning', 1]),
        decode=node('VAEDecodeTiled', samples=['sample', 0], vae=['vae', 0], tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8),
        audio_decode=node('VAEDecodeAudio', samples=['sample', 0], vae=['audio_vae', 0]),
        retain=node('PikaMemoryRetain', images=['decode', 0], audio=['audio_decode', 0], folder=str(folder)),
        video=node('CreateVideo', images=['retain', 0], audio=['retain', 1], fps=24.0),
        save=node('SaveVideo', video=['video', 0], filename_prefix=str(Path(folder)/'encoded'), format='mp4', codec='h264'))
    return g


class PikaComfyH3:
    recipe = staticmethod(recipe)
    graph = staticmethod(graph)
    uses_adapter = True

    def __init__(self, root, out):
        import asyncio
        import os
        import torch
        self.root, self.out = Path(root), Path(out)
        self.forwards = 0
        self.loaded = False
        for directory in (out / 'comfy', out / 'temp', out / 'user'):
            directory.mkdir(parents=True, exist_ok=True)
        deploy = self.root/'ComfyUI'
        sys.path.insert(0, str(deploy))
        original_argv = sys.argv
        sys.argv = ['memory-pika', '--base-directory', str(out/'comfy'), '--models-directory', str(self.root/'models'),
                    '--output-directory', str(out), '--temp-directory', str(out/'temp'), '--user-directory', str(out/'user'),
                    '--disable-api-nodes', '--disable-all-custom-nodes', '--disable-assets', '--disable-auto-launch']
        import comfy.options
        comfy.options.enable_args_parsing()
        import nodes, execution, folder_paths
        folder_paths.set_output_directory(str(out))
        folder_paths.set_temp_directory(str(out / 'temp'))
        folder_paths.set_user_directory(str(out / 'user'))
        from server import PromptServer
        from app.assets.manager import default_asset_manager
        self.loop = asyncio.new_event_loop(); asyncio.set_event_loop(self.loop)
        self.server = PromptServer(self.loop, default_asset_manager()); self.server.client_id = None
        self.loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
        sys.argv = original_argv
        self._install(nodes)
        self.execution = execution
        self.executor = execution.PromptExecutor(self.server, cache_type=execution.CacheType.CLASSIC,
            cache_args={'ram': 16, 'ram_inactive': 8}, asset_manager=self.server.asset_manager)
        import comfy.sd
        from .runtime_support import span, wrap
        for name in ('load_diffusion_model', 'load_clip'):
            wrap(comfy.sd, name, 'model_loading')
        wrap(comfy.sd.CLIP, 'encode_from_tokens_scheduled', 'prompt_encoding')
        wrap(comfy.sd.VAE, 'decode', 'vae_decoding')
        wrap(comfy.sd.VAE, 'decode_tiled', 'vae_tiled_decoding')
        original = comfy.sd.load_diffusion_model
        def load(*args, **kwargs):
            result = original(*args, **kwargs)
            model = result.model.diffusion_model
            forward = model.forward
            def count(*a, **kw):
                self.forwards += 1
                with span('denoising_forward'):
                    return forward(*a, **kw)
            model.forward = count
            return result
        comfy.sd.load_diffusion_model = load

    def _install(self, nodes):
        import numpy as np
        import torch
        from PIL import Image
        from .session_memory import write_json as atomic_json
        class Sigmas:
            @classmethod
            def INPUT_TYPES(cls): return {'required': {}}
            RETURN_TYPES = ('SIGMAS',); FUNCTION = 'run'; CATEGORY = 'memory/pika'
            def run(self): return (torch.tensor(SIGMAS, dtype=torch.float32),)
        class InputImage:
            @classmethod
            def INPUT_TYPES(cls): return {'required': {'path': ('STRING',)}}
            RETURN_TYPES = ('IMAGE',); FUNCTION = 'run'; CATEGORY = 'memory/pika'
            def run(self, path):
                with Image.open(path) as im:
                    return (torch.from_numpy(np.array(im.convert('RGB')).astype(np.float32)/255)[None],)
        nodes.NODE_CLASS_MAPPINGS.update(PikaMemorySigmas=Sigmas, PikaMemoryImage=InputImage,
                                        PikaMemoryFreshNoise=FreshNoise)
        import comfy.sd, comfy.lora
        original = comfy.sd.load_lora_for_models
        def checked(model, clip, lora, strength_model, strength_clip, lora_metadata=None):
            keys=comfy.lora.model_lora_keys_unet(model.model,{})
            names=[k.removesuffix('.lora_B.weight') for k in lora if k.endswith('.lora_B.weight')]
            if not names or any(k not in keys for k in names): raise ValueError('Incomplete Pika adapter coverage')
            result=original(model,clip,lora,strength_model,strength_clip,lora_metadata)
            if len(result[0].patches)<len(names): raise ValueError('Pika adapter was not fully applied')
            atomic_json(self.out/'pika-lora-coverage.json', {'matched_modules': len(names), 'strength': strength_model})
            return result
        comfy.sd.load_lora_for_models=checked

    def close(self):
        self.executor.reset()
        self.loop.close()
