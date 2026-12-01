"""Use the delivered endpoint when a raw MotionContext clip has a trimmed tail."""
from collections import deque
import json
from pathlib import Path


def has_undelivered_tail(config, index):
    if index < 1:
        return False
    previous = index - 1
    prefix = 22 if previous else 0
    tail = config['segment_raw_frames'][previous] - prefix - config['segment_retained_frames'][previous]
    if tail < 0:
        raise ValueError('Delivered frames exceed the decoded MotionContext clip.')
    return tail > 0


class DeliveredMotionTail:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'source_folder': ('STRING',), 'output_folder': ('STRING',),
                             'expected_frames': ('INT',), 'context_frames': ('INT',)}}

    RETURN_TYPES = ('IMAGE', 'AUDIO')
    FUNCTION = 'run'
    CATEGORY = 'video/motion-context'

    def run(self, source_folder, output_folder, expected_frames, context_frames):
        import av
        import numpy as np
        import torch
        source, output = Path(source_folder), Path(output_folder)
        if not 0 < context_frames <= expected_frames:
            raise ValueError('Context must fit the delivered segment.')
        frames = deque(maxlen=context_frames)
        total = 0
        with av.open(str(source/'segment.mp4')) as video:
            for frame in video.decode(video=0):
                frames.append(frame.to_ndarray(format='rgb24'))
                total += 1
        if total != expected_frames:
            raise ValueError('Delivered video length differs from the continuation contract.')
        audio = torch.load(source/'audio.pt', weights_only=True, map_location='cpu')
        rate, wave = audio['sample_rate'], audio['samples']
        if wave.ndim != 2 or wave.shape[1] != round(total / 24 * rate):
            raise ValueError('Delivered audio and video endpoints differ.')
        samples = round(context_frames / 24 * rate)
        tail = wave[:, -samples:].contiguous()
        if not torch.isfinite(tail).all():
            raise ValueError('Nonfinite delivered audio.')
        output.mkdir(parents=True, exist_ok=True)
        (output/'motion-context-source.json').write_text(json.dumps({
            'mode': 'delivered-pixels-and-audio-reencode', 'source_video': str(source/'segment.mp4'),
            'source_frame_interval': [total-context_frames, total], 'source_audio': str(source/'audio.pt'),
            'source_audio_sample_interval': [wave.shape[1]-samples, wave.shape[1]],
            'reason': 'Raw sampler output includes an undisplayed terminal tail.'}, indent=2)+'\n')
        images = torch.from_numpy(np.stack(frames)).float().div_(255)
        return images, {'waveform': tail[None], 'sample_rate': rate}
