import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from blue_team.rolling import ReleaseRejected, RollingService


def release(name, parent=None):
    return dict(id=name, parent=parent, adapter_sha256=name)


class Backend:
    def __init__(self):
        self.bound = {}
        self.started = Event()
        self.finish = Event()

    def bind(self, slot, r):
        if r["id"] == "broken":
            raise RuntimeError("corrupt adapter")
        self.bound[slot] = r["id"]

    def score(self, slot, row):
        if row.get("block"):
            self.started.set()
            if not self.finish.wait(2):
                raise TimeoutError("test barrier")
        return dict(p_yes=0.1 if self.bound[slot] == "v1" else 0.9)


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.backend = Backend()
        self.v1 = release("v1")
        self.v2 = release("v2", "v1")
        self.row = dict(comment_id="c", body_sha256="h")
        self.service = RollingService(self.backend, self.v1, "s", "offline_fifo", 4)
        self.addCleanup(self.service.close)
        self.addCleanup(self.backend.finish.set)

    def test_admission_pins_queued_and_inflight_requests(self):
        s = self.service
        a = s.submit("a", dict(self.row, block=True))
        self.assertTrue(self.backend.started.wait(1))
        b = s.submit("b", self.row)
        self.assertIs(b, s.submit("b", self.row))
        with self.assertRaises(ValueError):
            s.submit("b", dict(self.row, body_sha256="different"))
        commits = []

        def observe(fraction, version):
            self.assertEqual(s.submit(str(fraction), self.row, version="v2").result(1)["p_yes"], 0.9)

        with ThreadPoolExecutor(1) as workers:
            publication = workers.submit(
                s.publish, self.v2, lambda *_: None, observe, lambda r: commits.append(r["id"])
            )
            with s.cv:
                self.assertTrue(s.cv.wait_for(lambda: "B" not in s.ready, 1))
            self.assertFalse(publication.done())
            self.backend.finish.set()
            publication.result(2)
        self.assertEqual(
            [(f.result()["release_id"], f.result()["p_yes"]) for f in (a, b)], [("v1", 0.1)] * 2
        )
        self.assertEqual(self.backend.bound, {"A": "v2", "B": "v2"})
        s.publish(self.v2, None, None, None)
        self.assertEqual(commits, ["v2"])
        with self.assertRaises(ValueError):
            s.publish(release("late", "v1"), None, None, None)

    def test_failure_during_second_switch_and_failed_load_restore_service(self):
        def validate(slot, r):
            if slot == "A" and r["id"] == "v2":
                raise ValueError("parity")

        for r in (self.v2, release("broken", "v1")):
            with self.assertRaises(ReleaseRejected):
                self.service.publish(
                    r, validate, lambda *_: None, lambda *_: self.fail("unexpected commit")
                )
            self.assertEqual(self.backend.bound, {"A": "v1", "B": "v1"})
            self.assertEqual(self.service.submit(r["id"], self.row).result(1)["p_yes"], 0.1)

    def test_canary_and_commit_io_failure(self):
        def fail(*args):
            raise OSError("injected failure")

        for canary, commit in ((fail, lambda *_: None), (lambda *_: None, fail)):
            with self.assertRaises(ReleaseRejected):
                self.service.publish(self.v2, lambda *_: None, canary, commit)
            self.assertEqual(self.service.approved, self.v1)
            self.assertEqual(self.backend.bound, {"A": "v1", "B": "v1"})

    def test_overload_deadline_and_shutdown(self):
        s = self.service
        first = s.submit("x", dict(self.row, block=True))
        self.assertTrue(self.backend.started.wait(1))
        expired = s.submit("expired", self.row, timeout=0.001)
        s.submit("three", self.row)
        s.submit("four", self.row)
        with self.assertRaises(BufferError):
            s.submit("overload", self.row)
        time.sleep(0.005)
        self.backend.finish.set()
        first.result(1)
        with self.assertRaises(TimeoutError):
            expired.result(1)
        s.close()
        with self.assertRaises(RuntimeError):
            s.submit("after", self.row)
