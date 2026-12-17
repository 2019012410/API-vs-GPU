"""Version-pinned FIFO admission and drained, one-replica-at-a-time publication."""

import hashlib
import math
import time
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from queue import Queue
from threading import Condition, Lock, Thread

from .contracts import digest
from harness.core import canonical_json


class DeviceTurns:
    """Serialize bounded GPU work across runtimes, yielding to admitted inference."""

    def __init__(self):
        self.cv = Condition()
        self.pending = 0
        self.busy = False

    def pending_change(self, n):
        with self.cv:
            self.pending += n
            self.cv.notify_all()

    @contextmanager
    def turn(self, foreground=False):
        with self.cv:
            self.cv.wait_for(lambda: not self.busy and (foreground or not self.pending))
            self.busy = True
        try:
            yield
        finally:
            with self.cv:
                self.busy = False
                self.cv.notify_all()


@dataclass
class Call:
    request_id: str
    item: dict
    replica: str
    release: dict
    deadline: float
    submitted: float
    future: Future = field(default_factory=Future)
    agent_name = "blue-student"

    def get_pid(self):
        return self.request_id

    def set_start_time(self, value):
        self.started = value

    def set_status(self, value):
        self.status = value


class ReleaseRejected(RuntimeError):
    """The old release has been restored after a candidate failure."""


class RollingService:
    """submit() linearizes admission and version selection, including queued calls."""

    def __init__(self, backend, initial, student, driver="native", capacity=128):
        if capacity < 1 or driver not in {"native", "offline_fifo"}:
            raise ValueError("invalid service configuration")
        self.backend, self.student, self.capacity = backend, student, capacity
        self.cv = Condition()
        self.device = DeviceTurns()
        self.publish_lock = Lock()
        self.queue = Queue()
        self.inflight = {"A": 0, "B": 0}
        self.ready = {}
        self.approved = initial
        self.share = 100
        self.history = OrderedDict()
        self.closed = False
        self.next_replica = 0
        self.failed = {}
        self.scheduler = None
        for slot in self.inflight:
            backend.bind(slot, initial)
            self.ready[slot] = initial
        if driver == "native":
            from aios.scheduler.fifo_scheduler import FIFOScheduler

            self.scheduler = FIFOScheduler(
                llm=self,
                memory_manager=None,
                storage_manager=None,
                tool_manager=None,
                get_llm_syscall=self.queue.get_nowait,
                get_memory_syscall=None,
                get_storage_syscall=None,
                get_tool_syscall=None,
                log_mode="console",
                batch_interval=0.01,
            )
            self.scheduler.active = True
            self.scheduler.start_processing_threads([self.scheduler.process_llm_requests])
        else:
            self.thread = Thread(target=self._drain, name="blue-fifo")
            self.thread.start()

    def submit(self, request_id, item, *, version=None, timeout=3):
        if not request_id or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid request id or deadline")
        item = dict(item)
        fingerprint = digest(canonical_json([item, version]))
        with self.cv:
            if self.closed:
                raise RuntimeError("service closed")
            if request_id in self.history:
                previous, future = self.history[request_id]
                if previous != fingerprint:
                    raise ValueError("request id reused with different inputs")
                return future
            if sum(self.inflight.values()) >= self.capacity:
                raise BufferError("scoring queue full")
            slots = [s for s, r in self.ready.items() if version is None or r["id"] == version]
            if not slots:
                raise LookupError("requested version unavailable")
            if len(slots) == 2 and self.ready["A"]["id"] != self.ready["B"]["id"]:
                bucket = int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:4], "big") % 100
                slot = "B" if bucket < self.share else "A"
            else:
                slots.sort()
                slot = slots[self.next_replica % len(slots)]
                self.next_replica += 1
            now = time.monotonic()
            call = Call(request_id, item, slot, self.ready[slot], now + timeout, now)
            # Keep an idempotency window for completed requests, always retain queued/live ones.
            if len(self.history) >= self.capacity * 8:
                for key, (_, future) in list(self.history.items()):
                    if future.done():
                        del self.history[key]
                        break
            call.future.set_running_or_notify_cancel()
            self.history[request_id] = (fingerprint, call.future)
            self.inflight[slot] += 1
            self.device.pending_change(1)
            self.queue.put(call)
            return call.future

    def _drain(self):
        while (call := self.queue.get()) is not None:
            self.execute_llm_syscalls([call])

    def execute_llm_syscalls(self, calls):
        # One request is at most two bounded windows. Its version cannot change midway.
        for call in calls:
            error = None
            try:
                with self.device.turn(foreground=True):
                    if time.monotonic() >= call.deadline:
                        raise TimeoutError("scoring queue deadline expired")
                    started = time.monotonic()
                    result = self.backend.score(call.replica, call.item)
                end = time.monotonic()
                if end > call.deadline:
                    raise TimeoutError("scoring deadline exceeded")
                result = dict(
                    result,
                    student_id=self.student,
                    request_id=call.request_id,
                    replica=call.replica,
                    release_id=call.release["id"],
                    artifact_sha256=call.release["adapter_sha256"],
                    comment_id=call.item["comment_id"],
                    body_sha256=call.item["body_sha256"],
                    elapsed_ms=(end - call.submitted) * 1000,
                    queue_wait_ms=(started - call.submitted) * 1000,
                )
            except Exception as exc:
                error = exc
            with self.cv:
                if error:
                    self.failed[call.release["id"]] = self.failed.get(call.release["id"], 0) + 1
                self.inflight[call.replica] -= 1
                self.device.pending_change(-1)
                self.cv.notify_all()
            if not call.future.cancelled():
                if error:
                    call.future.set_exception(error)
                else:
                    call.future.set_result(result)

    def _withdraw(self, slot):
        with self.cv:
            self.ready.pop(slot, None)
            self.cv.notify_all()
            self.cv.wait_for(lambda: not self.inflight[slot])

    def _install(self, slot, release, validate):
        self._withdraw(slot)
        with self.device.turn():
            self.backend.bind(slot, release)
        # Parity probes yield after each row so the remaining replica can serve.
        validate(slot, release)
        with self.cv:
            self.ready[slot] = release

    def publish(self, candidate, validate, observe, commit):
        with self.publish_lock:
            if self.closed:
                raise RuntimeError("service closed")
            old = self.approved
            if candidate["id"] == old["id"] and candidate["adapter_sha256"] == old["adapter_sha256"]:
                return
            if candidate["parent"] != old["id"] or candidate["id"] == old["id"]:
                raise ValueError("stale release parent or duplicate version")
            touched_a = False
            try:
                with self.cv:
                    self.share = 0
                self._install("B", candidate, validate)
                for fraction in (5, 50, 100):
                    with self.cv:
                        self.share = fraction
                    observe(fraction, candidate)
                    with self.cv:
                        if self.failed.get(candidate["id"], 0):
                            raise ValueError("candidate scoring error during canary")
                touched_a = True
                self._install("A", candidate, validate)
                commit(candidate)
                self.approved = candidate
            except Exception as exc:
                # When A is withdrawn, B remains online until A is restored and warm.
                if touched_a:
                    self._install("A", old, validate)
                with self.cv:
                    self.share = 0
                self._install("B", old, validate)
                raise ReleaseRejected(str(exc)) from exc

    def score_probe(self, replica, item):
        with self.device.turn():
            return self.backend.score(replica, item)

    def close(self):
        with self.publish_lock, self.cv:
            if self.closed:
                return
            self.closed = True
            self.cv.wait_for(lambda: not any(self.inflight.values()))
        if self.scheduler is not None:
            self.scheduler.active = False
            self.scheduler.stop_processing_threads()
        else:
            self.queue.put(None)
            self.thread.join()
