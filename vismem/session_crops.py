"""Deterministic pixel crops for optional generator references; originals stay intact."""
import hashlib
import json
import math
from pathlib import Path


def crop_frame(archive, frame_id, box, purpose, excluded_content):
    """Box is normalized [left, top, right, bottom] in the supplied image."""
    from PIL import Image

    source = archive.get(frame_id)
    if source.get('crop'):
        raise ValueError('Crop the original source frame, not another crop.')
    if (not isinstance(box, list) or len(box) != 4 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                not math.isfinite(v) for v in box)):
        raise ValueError('box must contain four finite normalized numbers.')
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError('Use 0 <= left < right <= 1 and 0 <= top < bottom <= 1.')
    if any(not isinstance(v, str) or not v.strip() for v in (purpose, excluded_content)):
        raise ValueError('Describe purpose and excluded_content; use "none" if nothing is excluded.')
    with Image.open(source['path']) as image:
        width, height = image.size
        # Outward rounding preserves the requested region without padding or synthesis.
        pixels = [math.floor(left*width), math.floor(top*height),
                  math.ceil(right*width), math.ceil(bottom*height)]
        metadata = {'source_frame_id': frame_id, 'source_sha256': source['sha256'],
                    'source_dimensions': [width, height], 'box_xyxy_pixels': pixels,
                    'purpose': purpose, 'excluded_content': excluded_content}
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:24]
        ident = 'crop-' + key
        if ident in archive.frames:
            return archive.get(ident)
        path = archive.root / 'crops' / (ident + '.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        image.crop(pixels).convert('RGB').save(path)
    record = {**source, 'id': ident, 'path': str(path.resolve()),
              'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'mime_type': 'image/png',
              'caption': f'Pixel crop of {frame_id}; purpose is a request, not a verified fact.',
              'crop': metadata, 'dimensions': [pixels[2]-pixels[0], pixels[3]-pixels[1]]}
    archive.add([record])
    return record
