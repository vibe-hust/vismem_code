"""Native/Pika H3 MotionContext backends for live Full; no planner decisions stored here."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types
import uuid

from .motion_context_tail import DeliveredMotionTail, has_undelivered_tail
from .pika_comfy import PikaComfyH3, graph as pika_graph, recipe as pika_recipe, ADAPTERS

def backend_recipe(config):
    backend=config["backend"]
    if backend != "pika":raise ValueError("Unknown generator backend")
    return pika_recipe()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temp.replace(path)


def load_motion(root):
    package = Path(root)/'MotionContext'
    name = 'cafe_motion_context'
    module = types.ModuleType(name)
    module.__path__ = [str(package)]
    sys.modules[name] = module
    spec = importlib.util.spec_from_file_location(name+'.nodes', package/'nodes.py')
    nodes = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = nodes
    spec.loader.exec_module(nodes)
    return nodes


def install(nodes, root):
    import torch
    import numpy as np
    from PIL import Image
    from comfy.nested_tensor import NestedTensor
    mc = load_motion(root)

    class Source:
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'path': ('STRING',)}}
        RETURN_TYPES = ('LATENT',); FUNCTION = 'run'; CATEGORY = 'cafe-pilot'
        def run(self, path):
            pack = torch.load(path, weights_only=True, map_location='cpu')
            return ({'samples': NestedTensor([pack['video'], pack['audio']])},)

    class Capture:
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'latent': ('LATENT',), 'folder': ('STRING',)}}
        RETURN_TYPES = ('LATENT',); FUNCTION = 'run'; CATEGORY = 'cafe-pilot'
        def run(self, latent, folder):
            video, audio = latent['samples'].unbind()
            if not all(torch.isfinite(x).all() for x in (video, audio)):
                raise ValueError('Nonfinite native AV latent')
            p = Path(folder); p.mkdir(parents=True, exist_ok=True)
            torch.save({'video': video.detach().cpu(), 'audio': audio.detach().cpu()}, p/'native-av.pt')
            write(p/'native-av.json', {'video_shape': list(video.shape), 'audio_shape': list(audio.shape),
                  'source': 'sampler output; entire raw clip. Only the terminal segment can have an undisplayed tail; it is never reused.'})
            return (latent,)

    class Retain:
        @classmethod
        def INPUT_TYPES(cls):
            return {'required': {'images': ('IMAGE',), 'audio': ('AUDIO',), 'folder': ('STRING',),
                                 'expected': ('INT',), 'input_frames': ('INT',), 'frame_ids_json': ('STRING',)}}
        RETURN_TYPES = ('IMAGE', 'AUDIO'); FUNCTION = 'run'; CATEGORY = 'cafe-pilot'
        def run(self, images, audio, folder, expected, input_frames, frame_ids_json):
            if len(images) != input_frames or not 0 < expected <= input_frames or not torch.isfinite(images).all() or not torch.isfinite(audio['waveform']).all():
                raise ValueError('Invalid decoded/trimmed AV output')
            p = Path(folder); p.mkdir(parents=True, exist_ok=True)
            rate = audio['sample_rate']; wave = audio['waveform'][0, :, :round(expected/24*rate)].detach().cpu().contiguous()
            if wave.shape != (2, round(expected/24*rate)):
                raise ValueError('Audio does not match delivered video duration')
            images = images[:expected]
            mapping = {'first-frame': 0, 'last-frame': expected-1}
            for fid in json.loads(frame_ids_json):
                old_index = int(fid.split('-f')[1])
                mapping[fid] = round(old_index*(expected-1)/119)
            for name, index in mapping.items():
                pixels = (images[index].detach().cpu().clamp(0, 1)*255).round().byte().numpy()
                Image.fromarray(pixels).save(p/(name+'.png'))
            write(p/'frame-bindings.json', {'legacy_normalized_index_range': [0,119],
                                          'new_delivered_frames': expected, 'bindings': mapping})
            torch.save({'samples': wave, 'sample_rate': rate}, p/'audio.pt')
            return images, {**audio, 'waveform': wave[None]}

    nodes.NODE_CLASS_MAPPINGS.update(CafeMotionSource=Source, CafeMotionCapture=Capture,
        CafeMotionRetain=Retain, DeliveredMotionTail=DeliveredMotionTail, MiniMaxH3MotionContext=mc.MiniMaxH3MotionContext,
        MiniMaxH3MotionContextTrim=mc.MiniMaxH3MotionContextTrim)
    return mc


def graph(prompt, references, first_frame, index, config, folder):
    folder = Path(folder)
    backend_recipe(config)
    g = pika_graph(prompt, references, first_frame, index, config, folder)
    def node(kind, **inputs): return {'class_type': kind, 'inputs': inputs}
    g['conditioning']['inputs']['length'] = config['segment_raw_frames'][index]
    g.pop('first_frame', None)
    if index:
        source = folder.parent/f'{index-1:02d}'/'native-av.pt'
        g['motion_source'] = node('CafeMotionSource', path=str(source))
        g['motion'] = node('MiniMaxH3MotionContext', conditioning=['conditioning',0], vae=['vae',0],
            latent=['conditioning',1], context_length='22', audio_context_length=18,
            context_latent=['motion_source',0])
        if has_undelivered_tail(config,index):
            g['motion_source'] = node('DeliveredMotionTail', source_folder=str(source.parent),
                output_folder=str(folder), expected_frames=config['segment_retained_frames'][index-1], context_frames=22)
            g['motion']['inputs'].pop('context_latent')
            g['motion']['inputs'].update(context_frames=['motion_source',0], context_audio=['motion_source',1], audio_vae=['audio_vae',0])
        g['guider']['inputs']['conditioning'] = ['motion',0]
    g['capture'] = node('CafeMotionCapture', latent=['sample',0], folder=str(folder))
    g['decode']['inputs']['samples'] = ['capture',0]
    g['audio_decode']['inputs']['samples'] = ['capture',0]
    g['trim'] = node('MiniMaxH3MotionContextTrim', images=['decode',0], audio=['audio_decode',0],
                     trim_frames=['motion',1] if index else 0, fps=24.0, match_tail=True)
    g['retain'] = node('CafeMotionRetain', images=['trim',0], audio=['trim',1], folder=str(folder),
                        expected=config['segment_retained_frames'][index],
                        input_frames=config['segment_raw_frames'][index]-(22 if index else 0), frame_ids_json=json.dumps(config['save_ids'][str(index)]))
    return g


class Engine(PikaComfyH3):
    check_binding = None
    graph = staticmethod(graph)
    def _install(self, nodes):
        super()._install(nodes)
        install(nodes, self.root)

    def generate_clip(self, folder, prompt, references, index, config, first_frame):
        import torch
        from .runtime_support import span
        from .media import inspect_video
        from .segment_memory import release_segment_memory
        memory_release = release_segment_memory(self.executor)
        folder.mkdir(parents=True, exist_ok=False)
        write(folder/'segment-memory-release.json', memory_release)
        selected_recipe=backend_recipe(config)
        if config['backend']=='pika':
            task='ref2va' if index else 'fl2va'
            if not hasattr(self,'verified_adapters'):self.verified_adapters=set()
            if task not in self.verified_adapters:
                adapter=self.root/'models/loras'/ADAPTERS[task][0]
                checksum=hashlib.sha256()
                with adapter.open('rb') as stream:
                    while chunk:=stream.read(8*1024*1024):checksum.update(chunk)
                if checksum.hexdigest()!=ADAPTERS[task][1]:raise ValueError('Pika adapter checksum mismatch')
                self.verified_adapters.add(task)
        g = graph(prompt, references, first_frame, index, config, folder)
        write(folder/'graph.json', g); (folder/'prompt.txt').write_text(prompt)
        write(folder/'inputs.json', [{'path': str(p), 'sha256': hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in references])
        valid = self.loop.run_until_complete(self.execution.validate_prompt(str(uuid.uuid4()), g, None))
        if not valid[0]: raise ValueError(f'Invalid graph: {valid[1:]}')
        if index:
            from .matched import publish_full
            publish_full(folder, index)
            if self.check_binding is not None:
                self.check_binding(folder, index)
        self.forwards = 0
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with span('generation_including_encoding_decode', segment=index):
            self.loop.run_until_complete(self.executor.execute_async(g, str(uuid.uuid4()), execute_outputs=valid[2]))
        write(folder/'graph-execution.json', self.executor.status_messages)
        if not self.executor.success: raise RuntimeError('Graph failed; see graph-execution.json')
        if self.forwards != selected_recipe['reference_denoising_forwards']: raise ValueError(f'Unexpected denoising forwards: {self.forwards}')
        videos = list(folder.glob('encoded*.mp4'))
        if len(videos) != 1: raise ValueError('Expected one encoded segment')
        videos[0].rename(folder/'segment.mp4')
        expected = config['segment_retained_frames'][index]
        details = inspect_video(folder/'segment.mp4', expected, config['width'], config['height'])
        result = dict(status='complete', segment=index, mode='Ref2VA' if index else 'T2VA',
            elapsed_seconds=time.monotonic()-started, denoising_forwards=self.forwards,
            backend=config["backend"], reference_recipe=selected_recipe, references=len(references), raw_frames=config['segment_raw_frames'][index],
            tail_trim_frames=config['segment_raw_frames'][index]-(22 if index else 0)-expected,
            trim_frames=22 if index else 0, delivered_frames=expected,
            native_context_source=str(folder.parent/f'{index-1:02d}'/('segment.mp4' if has_undelivered_tail(config,index) else 'native-av.pt')) if index else None,
            motion_context_source_mode='delivered-pixels-and-audio' if has_undelivered_tail(config,index) else 'native-latent',
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, **details)
        write(folder/'result.json', result)
        return result


def assemble(out, config):
    from fractions import Fraction
    import av
    import torch
    from .media import inspect_video
    audio_parts = [torch.load(out/'segments'/f'{i:02d}'/'audio.pt', weights_only=True) for i in range(len(config['segment_retained_frames']))]
    rate = audio_parts[0]['sample_rate']
    assert all(a['sample_rate'] == rate for a in audio_parts)
    samples = torch.cat([a['samples'] for a in audio_parts], dim=1).numpy()
    count = 0
    with av.open(str(out/'video.partial.mp4'), 'w', format='mp4') as target:
        vs = target.add_stream('libx264', rate=24); vs.width=config['width']; vs.height=config['height']
        vs.pix_fmt='yuv420p'; vs.options={'crf':'18','preset':'fast'}; vs.codec_context.thread_count=8
        aus = target.add_stream('aac', rate=rate); aus.layout='stereo'; aus.bit_rate=192000
        for i in range(len(config['segment_retained_frames'])):
            before=count
            with av.open(str(out/'segments'/f'{i:02d}'/'segment.mp4')) as src:
                for frame in src.decode(video=0):
                    frame.pts, frame.time_base = count, Fraction(1,24)
                    for pkt in vs.encode(frame): target.mux(pkt)
                    count += 1
            assert count-before == config['segment_retained_frames'][i]
        for pkt in vs.encode(): target.mux(pkt)
        for start in range(0, samples.shape[1], 4096):
            frame=av.AudioFrame.from_ndarray(samples[:,start:start+4096].copy(),format='fltp',layout='stereo')
            frame.sample_rate=rate; frame.time_base=Fraction(1,rate); frame.pts=start
            for pkt in aus.encode(frame): target.mux(pkt)
        for pkt in aus.encode(): target.mux(pkt)
    details=inspect_video(out/'video.partial.mp4',sum(config['segment_retained_frames']),config['width'],config['height'])
    (out/'video.partial.mp4').rename(out/'video.mp4')
    return details

