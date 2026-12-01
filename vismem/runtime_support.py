"""Measure model loading, sampling and export stages."""
import contextlib
from contextvars import ContextVar
import functools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

_span_context = ContextVar('stage_timing_context', default={})

# Nested spans are inclusive; their durations must not be summed as disjoint work.
def event(value):
    out = os.environ.get('VISMEM_TIMING_DIR')
    if not out:
        return
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    value.update(pid=os.getpid(), baseline=os.environ.get('VISMEM_POLICY'), timestamp=time.time())
    fd = os.open(folder / 'stage-timings.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (json.dumps(value, default=str) + '\n').encode())
    finally:
        os.close(fd)


def sync():
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()


@contextlib.contextmanager
def span(stage, **details):
    parent = _span_context.get()
    details = {**{k: v for k, v in parent.items() if k not in ('span_id', 'parent_span_id')},
               **details, 'span_id': uuid.uuid4().hex, 'parent_span_id': parent.get('span_id')}
    token = _span_context.set(details)
    sync()
    started = time.perf_counter()
    event({'event': 'start', 'stage': stage, **details})
    status = 'complete'
    try:
        yield
    except BaseException:
        status = 'failed'
        raise
    finally:
        try:
            sync()
        except Exception:
            pass  # Preserve the original inference failure in the timing record.
        event({'event': 'end', 'stage': stage, 'seconds': time.perf_counter() - started,
               'status': status, **details})
        _span_context.reset(token)


def wrap(obj, name, stage):
    original = getattr(obj, name)

    @functools.wraps(original)
    def measured(*args, **kwargs):
        with span(stage, call=name):
            return original(*args, **kwargs)

    setattr(obj, name, measured)


def totals(*, pid=None):
    path = Path(os.environ['VISMEM_TIMING_DIR']) / 'stage-timings.jsonl'
    result = {}
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record['event'] == 'end' and (pid is None or record.get('pid') == pid):
                result[record['stage']] = result.get(record['stage'], 0) + record['seconds']
    return result
