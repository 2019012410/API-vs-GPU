"""Stateless adapter for FIFOScheduler's llm.execute_llm_syscalls(batch) contract."""

import json
import time
from types import SimpleNamespace


class ScoreAdapter:
    def __init__(self, score_batch, student_id, model_version, response_type=None):
        if response_type is None:
            from cerebrum.llm.apis import LLMResponse

            response_type = LLMResponse
        self.response_type = response_type
        self.score_batch = score_batch
        self.student = student_id
        self.version = model_version

    def execute_llm_syscalls(self, syscalls):
        try:
            items = []
            for call in syscalls:
                request = json.loads(call.query.messages[-1]["content"])
                if request["student_id"] != self.student or request["model_version"] != self.version:
                    raise ValueError("stale model version")
                items.append(request["item"])
            scores = self.score_batch(items)
            if len(scores) != len(syscalls):
                raise ValueError("incomplete scorer response")
            responses = [
                self.response_type(
                    response_message=json.dumps(
                        dict(
                            score,
                            comment_id=item["comment_id"],
                            body_sha256=item["body_sha256"],
                            student_id=self.student,
                            model_version=self.version,
                        )
                    ),
                    finished=True,
                    status_code=200,
                )
                for item, score in zip(items, scores, strict=True)
            ]
        except Exception as exc:
            responses = [
                self.response_type(response_message=None, error=str(exc), finished=True, status_code=500)
                for _ in syscalls
            ]
        for call, response in zip(syscalls, responses, strict=True):
            call.set_response(response)
            call.set_status("done")
            call.set_end_time(time.time())
            call.event.set()


def fifo_score(scorer, rows, student, version, native=False):
    """Offline FIFO batch driver using the same upstream syscall/response adapter."""
    from queue import Queue
    from threading import Event

    class Request:
        agent_name = "jigsaw-blue-scorer"

        def __init__(self, row, i):
            self.pid = i
            self.event = Event()
            self.enqueued = time.time()
            self.query = SimpleNamespace(
                messages=[
                    {
                        "role": "user",
                        "content": json.dumps(dict(item=row, student_id=student, model_version=version)),
                    }
                ]
            )

        def set_start_time(self, value):
            self.start = value

        def get_pid(self):
            return self.pid

        def set_status(self, value):
            self.status = value

        def set_response(self, value):
            self.response = value

        def set_end_time(self, value):
            self.end = value

    adapter = ScoreAdapter(scorer.score, student, version, None if native else SimpleNamespace)
    calls = [Request(r, i) for i, r in enumerate(rows)]
    if native:
        from aios.scheduler.fifo_scheduler import FIFOScheduler

        queue = Queue()
        for call in calls:
            queue.put(call)
        scheduler = FIFOScheduler(
            llm=adapter,
            memory_manager=None,
            storage_manager=None,
            tool_manager=None,
            log_mode="console",
            get_llm_syscall=queue.get_nowait,
            get_memory_syscall=None,
            get_storage_syscall=None,
            get_tool_syscall=None,
            batch_interval=0.01,
        )
        scheduler.active = True
        scheduler.start_processing_threads([scheduler.process_llm_requests])
        try:
            for call in calls:
                if not call.event.wait(120):
                    raise TimeoutError("AIOS batch did not finish")
        finally:
            scheduler.active = False
            scheduler.stop_processing_threads()
    else:
        for at in range(0, len(calls), scorer.batch):
            chunk = calls[at : at + scorer.batch]
            for call in chunk:
                call.set_start_time(time.time())
            adapter.execute_llm_syscalls(chunk)
    result = []
    for call in calls:
        if not call.event.is_set() or call.response.status_code != 200:
            raise ValueError("AIOS scorer failed")
        row = json.loads(call.response.response_message)
        row["queue_wait_ms"] = max(0, (call.start - call.enqueued) * 1000)
        result.append(row)
    return result
