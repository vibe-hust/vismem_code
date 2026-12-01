"""Reference-source controls for Full-session ablations (no model or GPU calls)."""
from copy import deepcopy
import hashlib
import random


ABLATION_DEFAULTS = {'reference_selection': 'agent', 'historical_revisit': True,
                     'fixed_reference_count': None, 'reference_random_seed': None}


def original_id(archive, ident):
    frame = archive.frames[ident]
    return frame.get('crop', {}).get('source_frame_id', ident)


def recent_candidates(archive, opening_id, limit=8):
    """Latest sampled originals, strictly before the fixed endpoint; no crops/future."""
    endpoint = archive.frames[opening_id]
    frames = [f for f in archive.frames.values()
              if not f.get('crop') and f['id'] != opening_id
              and f['segment'] <= endpoint['segment']
              and f['time_seconds'] < endpoint['time_seconds']]
    frames.sort(key=lambda f: (f['time_seconds'], f['segment'], f['frame'], f['id']), reverse=True)
    return [archive.describe(f['id']) for f in frames[:limit]]


def random_candidates(archive, opening_id, limit, seed):
    """Uniform without replacement over causal sampled originals; replayable per turn.

    Pool order and the endpoint-specific RNG seed do not depend on captions,
    crops, prompt contents or archive insertion order. Sort the chosen set by
    recency only for reference-label presentation, never for choosing the set.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError('random_k requires a nonnegative integer reference_random_seed.')
    pool = recent_candidates(archive, opening_id, len(archive.frames))
    if len(pool) < limit:
        raise ValueError(f'Need {limit} sampled historical originals, found {len(pool)}.')
    material = f'random-k-whole-frames-v1\n{seed}\n{opening_id}'.encode()
    turn_seed = int.from_bytes(hashlib.sha256(material).digest(), 'big')
    indices = sorted(random.Random(turn_seed).sample(range(len(pool)), limit))
    return [pool[index] for index in indices]


def fixed_candidates(archive, opening_id, count, selection, seed=None):
    if selection == 'recent_k':
        return recent_candidates(archive, opening_id, count)
    if selection == 'random_k':
        return random_candidates(archive, opening_id, count, seed)
    raise ValueError('Unknown fixed reference selection.')


def recent_references(plan, archive, opening_id, fixed_k, *, generate_next=True):
    return fixed_references(plan, archive, opening_id, fixed_k, generate_next=generate_next)


def fixed_references(plan, archive, opening_id, fixed_k, *, generate_next=True,
                     selection='recent_k', seed=None):
    """Validate fixed K most recent whole frames; preserve their own attributes.

    Never transfer coordinates or descriptions from a different source image.
    A mismatch is a protocol error to return to the planner, not a silent rewrite.
    """
    references = plan['references']
    if type(fixed_k) is not int or not 1 <= fixed_k <= 8:
        raise ValueError('Fixed reference count must be an integer from 1 to 8.')
    count = fixed_k if generate_next else 0
    candidates = fixed_candidates(archive, opening_id, count, selection, seed)
    expected = [f['id'] for f in candidates]
    ids = [r['frame_id'] for r in references]
    if len(expected) != count:
        raise ValueError(f'Need {count} sampled historical originals, found {len(expected)}.')
    if len(ids) != count or set(ids) != set(expected):
        raise ValueError(f'{selection} requires exactly {count} whole-frame originals: {expected}. '
                         'K is fixed by the experiment, not chosen by the planner. '
                         'Do not submit crop IDs or change the number of images. '
                         'Write attributes for these actual whole frames. No memory changes were committed.')
    by_source = dict(zip(ids, references))
    ordered = [deepcopy(by_source[ident]) for ident in expected]
    audit = {'policy': selection, 'revision': ('random-k-whole-frames-v1' if selection == 'random_k'
                                             else 'fixed-k-whole-frames-v2'),
                     'configured_k': fixed_k, 'k': len(ordered), 'generation_requested': generate_next,
                     'candidate_source_ids': [f['id'] for f in candidates],
                     'selected_source_ids': expected,
                     'selected_reference_ids': [r['frame_id'] for r in ordered],
                     'crop_policy': 'whole_frame_generator_references_only'}
    if selection == 'random_k':
        audit.update(reference_random_seed=seed, endpoint_id=opening_id,
                     sampling='uniform_without_replacement_over_sampled_originals',
                     rng='Python random.Random(SHA256(revision + newline + seed + newline + endpoint_id))',
                     eligible_source_ids=[f['id'] for f in recent_candidates(archive, opening_id, len(archive.frames))])
    return ordered, audit


RECENT_INSTRUCTIONS = '''
Reference-source ablation: reference_selection=recent_k.
K is FIXED by the experiment; see fixed_reference_count in the current input.
For generation, use exactly ALL original IDs in recent_reference_candidates,
in newest-first order. Do not change K, skip an inconvenient frame, or choose an
older source. These generator references must be WHOLE original frames, not crops.
You may inspect any permitted history for reasoning and prompt planning as usual.
You may view crops for your own reasoning, but never submit a crop ID as a
generator reference. Describe the actual whole frame in attributes; excluded
content remains in its pixels. The endpoint is separate and does not count in K.
Report uncertainty/conflicts in state_compatibility; this does not change the
fixed source order or count. When generation_requested=false (final observation
only), use references=[]; no generator input is constructed from that observation.
The host validates the reference IDs, whole-frame identity and count before accepting.
'''


RANDOM_INSTRUCTIONS = '''
Reference-source ablation: reference_selection=random_k.
The host samples K distinct original frames uniformly from ALL sampled history
strictly before the endpoint. K and the random seed are fixed by the experiment.
For generation, use exactly ALL IDs in random_reference_candidates, in the
supplied order. The sampled set is fixed throughout this turn, retries and resume.
Do not change K, replace an inconvenient source, or submit crops as references.
These generator references must be WHOLE original frames. You may inspect any
permitted history and crops for your own reasoning and prompt planning as usual.
Describe the actual selected whole frames in attributes and report conflicting
content in state_compatibility; this does not permit replacing a selected image.
The endpoint is separate and does not count in K. When generation_requested=false
(final observation only), use references=[]; no further clip will be generated.
The host validates source identity and count before accepting the plan.
'''


NO_REVISIT_INSTRUCTIONS = '''
Historical-revisit ablation: historical_revisit=false.
Read/search STATE, TIMELINE and the full frame caption directory as usual and
choose historical generator references by their text/IDs. Historical originals
remain available to the GENERATOR, but tools cannot return their pixels to YOU.
inspect_frames (including force_reload) and crop_frame may return pixels only
from newly_observed_frames in this planning turn, or crops of those frames.
Old images already retained in this conversation are not erased; do not claim
this experiment removes prior visual exposure. After handover, old image text
is remembered evidence, not fresh visual verification. Keep uncertainty explicit.
Do not attempt to recover old pixels through crop IDs or file paths. For an old
unviewed crop choose its original frame using the caption, or omit that reference.
'''
