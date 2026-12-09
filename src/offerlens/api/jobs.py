"""Background jobs for slow AI work.

An offer analysis takes about a minute on the free tier. An HTTP request shouldn't hang that
long, so the API starts a job and returns its id at once; the browser then polls
GET /api/jobs/{id} and shows the live progress steps until the job is done.

Plain threads are enough here: the work is waiting on the LLM provider, not on the CPU, and
this is a single-user local app. Jobs live in memory and are gone after a restart; finished
results are saved to the store by the job itself.
"""

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["running", "done", "error"]


class Job(BaseModel):
    id: str
    kind: str
    status: Status = "running"
    steps: list[str] = Field(default_factory=list)  # live progress lines
    result: Any = None
    error: str | None = None


class JobRunner:
    def __init__(self, workers: int = 2, keep: int = 50):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._keep = keep

    def start(self, kind: str, fn: Callable[[Callable[[str], None]], Any]) -> Job:
        """Run fn(step) in the background. fn reports progress by calling step("...")."""
        job = Job(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self._jobs[job.id] = job
            for old in list(self._jobs)[: max(0, len(self._jobs) - self._keep)]:
                if self._jobs[old].status != "running":
                    del self._jobs[old]

        def step(line: str) -> None:
            job.steps.append(str(line))

        def run() -> None:
            try:
                job.result = fn(step)
                job.status = "done"
            except Exception as e:  # noqa: BLE001 - shown to the user as the job's error
                job.error = f"{type(e).__name__}: {e}"
                job.status = "error"

        self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def wait(self, job_id: str, timeout: float = 10) -> Job | None:
        """For tests: block until the job has finished."""
        import time

        end = time.time() + timeout
        while time.time() < end:
            job = self.get(job_id)
            if job is None or job.status != "running":
                return job
            time.sleep(0.01)
        return self.get(job_id)
