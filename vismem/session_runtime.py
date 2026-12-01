"""Cooperative allocation stop; independent of model context-window policy."""
import math
import signal
import time


class SessionPaused(RuntimeError):
    pass


class AllocationStop:
    def __init__(self, stop_before_epoch=None):
        if stop_before_epoch is not None and not math.isfinite(stop_before_epoch):
            raise ValueError('Allocation deadline must be finite.')
        self.deadline = stop_before_epoch
        self.requested = False

    def __enter__(self):
        self.previous = signal.signal(signal.SIGUSR1, self.request)
        return self

    def request(self, signum, frame):
        # Finish the current API response or GPU segment; never interrupt writes.
        self.requested = True

    def check(self):
        if self.requested or (self.deadline is not None and time.time() >= self.deadline):
            raise SessionPaused('Allocation stop requested; continue with --resume.')

    def __exit__(self, *exc):
        signal.signal(signal.SIGUSR1, self.previous)
