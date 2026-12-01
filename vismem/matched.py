"""Only ordered full/crop slot types cross from Full to the Uniform branch."""
import hashlib
import json
from pathlib import Path
import os
import tempfile

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
        return h.hexdigest()

def graph_paths(graph):
    slots=graph['conditioning']['inputs']
    keys=[key for key in slots if key.startswith('ref_images.ref_image_')]
    paths = []
    for i in range(len(keys)):
        node,port = slots[f'ref_images.ref_image_{i}']
        if port != 0 or graph[node]['class_type'] != 'PikaMemoryImage':
            raise ValueError('Unexpected H3 reference input')
        paths.append(graph[node]['inputs']['path'])
    return paths


class BindingConflict(ValueError):
    """Published or admitted reference evidence disagrees with the generation input."""


def segment_binding(result, i, method, case, source_hash, revision=None):
    """Reconstruct ordered slots from the exact graph, input manifest and bound plan bytes."""
    try:
        meta = read(result/'manifest.json')
        if (meta['method'],meta['source']['case_id'],meta['source']['source_sha256']) != (method,case,source_hash):
            raise ValueError('Method, scene or frozen source mismatch')
        if revision is not None and meta['source'].get('author_revision')!=revision:
            raise ValueError('Frozen author revision mismatch')
        segment = result/'segments'/f'{i:02d}'
        evidence = [p.read_bytes() for p in (segment/'graph.json',segment/'inputs.json',result/'bound-plans'/f'{i:02d}.json')]
        graph,inputs,bound = map(json.loads,evidence)
        paths = graph_paths(graph)
        refs = bound['plan']['references']
        if (graph['conditioning']['class_type'] != 'MiniMaxH3ReferenceToVideo'
                or not 1 <= len(paths) <= 9 or len(refs) != len(paths)-1
                or paths != [x['path'] for x in inputs] or paths != bound['reference_paths']
                or bound['prompt'] != graph['conditioning']['inputs']['prompt']
                or graph['noise']['inputs']['noise_seed'] != i):
            raise ValueError('Graph, bound plan and ordered inputs disagree')
        endpoint = result/'segments'/f'{i-1:02d}'/'last-frame.png'
        if Path(paths[0]) != endpoint or endpoint.resolve() != endpoint.absolute():
            raise ValueError('Previous endpoint belongs to another segment or branch')
        archive = read(result/'archive/frame-index.json')
        kinds = []
        for ref, path, item in zip(refs,paths[1:],inputs[1:]):
            fid = ref['frame_id']
            frame = archive[fid]
            crop = bool(frame.get('crop'))
            folder = result/'archive'/('crops' if crop else 'images')
            if (frame['id'] != fid or frame['path'] != path or frame['sha256'] != item['sha256']
                    or not 0 <= frame['segment'] < i or crop != fid.startswith('crop-')
                    or folder not in Path(path).resolve().parents or Path(path).stem != fid):
                raise ValueError('Selected frame ID, kind, path or branch history disagrees')
            kinds.append('crop' if crop else 'whole')
        if any(digest(x['path']) != x['sha256'] for x in inputs):
            raise ValueError('Reference image bytes changed')
        if method == 'uniform_matched':
            accepted = read(result/'planner/plans'/f'plan-{i:04d}.json')
            if accepted['plan'] != bound['plan'] or accepted['fixed_generator_ids'] != [r['frame_id'] for r in refs]:
                raise ValueError('Uniform graph disagrees with the accepted fixed reference IDs')
        signature = hashlib.sha256(b''.join(hashlib.sha256(raw).digest() for raw in evidence)).hexdigest()
        receipt=dict(case=case,segment=i,source_sha256=source_hash,slots=kinds,binding_sha256=signature)
        if revision is not None:
            receipt['author_revision']=revision
        return receipt
    except (ValueError,OSError,KeyError,TypeError,IndexError) as error:
        raise BindingConflict(f'{case} {method} S{i+1} binding: {error}') from error


def full_shapes(result, case, source_hash):
    schedule = read(result/'manifest.json')['generator_config']['segment_retained_frames']
    media = read(result/'video-result.json')
    if (read(result/'status.json')['status'] != 'complete' or media['frames'] != sum(schedule)
            or digest(result/'video.mp4') != media['video_sha256']):
        raise ValueError('Full video is incomplete or changed')
    shapes = {}
    for i in range(1, len(schedule)):
        receipt = published_full(result, i, case, source_hash, read(result/'manifest.json')['source'].get('author_revision'))
        if receipt is None:
            raise BindingConflict('Missing verified Full graph')
        shapes[str(i)] = receipt['slots']
    return shapes


def published_full(result,i,case,source_hash,revision=None):
    path = result/'slot-types'/f'{i:02d}.json'
    try:
        record = read(path)
    except FileNotFoundError:
        if not (result/'completed'/f'{i:02d}.json').exists():
            return None
        try:
            record = read(path)
        except FileNotFoundError as error:
            raise BindingConflict(f'{case} Full S{i+1} completed with missing publication') from error
    except ValueError as error:
        raise BindingConflict(f'{case} Full S{i+1} invalid publication') from error
    actual = segment_binding(result,i,'full',case,source_hash,revision)
    if actual != record:
        raise BindingConflict(f'{case} Full S{i+1} publication disagrees with actual generator binding')
    return actual


def publish_full(folder,index):
    result=folder.parent.parent
    manifest=read(result/'manifest.json')
    if manifest['method']!='full':return
    source=manifest['source']
    receipt=segment_binding(result,index,'full',source['case_id'],source['source_sha256'],source.get('author_revision'))
    dest=result/'slot-types'/f'{index:02d}.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Publish a complete record once. Competing writers cannot replace the first binding.
    with tempfile.NamedTemporaryFile('w',dir=dest.parent) as tmp:
        json.dump(receipt,tmp)
        tmp.flush()
        try:
            os.link(tmp.name,dest)
        except FileExistsError:
            if read(dest)!=receipt:
                raise BindingConflict('Previously published Full binding changed')


def uniform_ids(archive, endpoint_id, index, kinds, retained_frames):
    """Choose this branch's ordered generator IDs before planning the segment."""
    if not isinstance(kinds, list) or len(kinds) > 8 or any(k not in ('whole', 'crop') for k in kinds):
        raise ValueError('Missing or invalid Full slot types')
    offsets = [sum(retained_frames[:i]) for i in range(index)]
    candidates = sorted((offsets[f['segment']] + f['frame'], f['id']) for f in archive.frames.values()
                        if not f.get('crop') and 0 <= f['segment'] < index and f['id'] != endpoint_id)
    count = len(kinds)
    if len(candidates) < count:
        raise ValueError('Too few distinct Uniform history frames')
    selected = []
    lower = 0
    for j, kind in enumerate(kinds):
        # Target = first + (last - first) * (2j + 1) / (2k), in exact global frame units.
        first, last = candidates[0][0], candidates[-1][0]
        target = 2 * count * first + (last - first) * (2 * j + 1)
        upper = len(candidates) - (count - j - 1)
        n = min(range(lower, upper), key=lambda n: (abs(2 * count * candidates[n][0] - target), n))
        lower = n + 1
        frame = archive.get(candidates[n][1])
        if not Path(frame['path']).resolve().is_relative_to(archive.root.resolve()):
            raise ValueError('Reference points outside the Uniform archive')
        if kind == 'crop':
            from .session_crops import crop_frame
            frame = crop_frame(archive, frame['id'], [.25, .25, .75, .75],
                               'Central half of this Uniform history frame', 'Outer quarters of source frame')
        selected.append(frame['id'])
    return selected
