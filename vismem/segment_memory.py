"""Release previous inference state before each clip; keep disk evidence unchanged."""
import gc
import time


def release_segment_memory(executor):
    import torch
    import comfy.model_management as memory

    started = time.monotonic()

    def snapshot():
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        return {'allocated_bytes': torch.cuda.memory_allocated(),
                'reserved_bytes': torch.cuda.memory_reserved(),
                'free_bytes': free, 'total_bytes': total}

    before = snapshot()
    # Reset the actual Comfy cache, including tensors retained by completed nodes.
    executor.reset()
    gc.collect()
    # A continuation may reuse the same Ref2VA model; explicitly unload it before
    # the next multimodal encoder call instead of relying on lazy eviction.
    memory.unload_all_models()
    gc.collect()
    memory.soft_empty_cache(force=True)
    after = snapshot()
    return {'revision': 'release-before-each-clip-v1', 'before': before, 'after': after,
            'elapsed_seconds': time.monotonic()-started,
            'experiment_inputs_changed': False}
