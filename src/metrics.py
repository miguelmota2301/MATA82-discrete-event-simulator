from dataclasses import dataclass, field
from typing import Dict, List, Optional
from .models import ExecutionSlice, Job, Task


@dataclass
class SimulationReport:
    algorithm: str
    num_processors: int
    horizon: float
    total_utilization: float
    schedulable: bool
    deadline_misses: int
    preemptions: int
    migrations: int
    event_jumps: int
    events_processed: int
    proc_utilization: Dict[int, float]
    avg_response_time: Dict[int, Optional[float]]
    missed_jobs: List[str] = field(default_factory=list)


def compute_metrics(
    algorithm: str,
    tasks: List[Task],
    num_procs: int,
    horizon: float,
    slices: List[ExecutionSlice],
    jobs: List[Job],
    event_jumps: int,
    events_processed: int,
    preemptions: int,
    migrations: int,
) -> SimulationReport:
    busy_time = {p: 0.0 for p in range(num_procs)}
    for sl in slices:
        busy_time[sl.proc_id] += (sl.end - sl.start)

    proc_util = {
        p: round(busy_time[p] / horizon, 4) if horizon > 0 else 0.0
        for p in range(num_procs)
    }

    response_times: Dict[int, List[float]] = {t.id: [] for t in tasks}
    missed_jobs = []
    for job in jobs:
        if job.missed_deadline:
            missed_jobs.append(f"{job.label} (d={job.deadline})")
        if job.completion_time is not None:
            response_times[job.task_id].append(round(job.completion_time - job.release, 6))

    avg_resp = {
        tid: round(sum(vals) / len(vals), 4) if vals else None
        for tid, vals in response_times.items()
    }

    total_u = round(sum(t.utilization for t in tasks), 4)
    misses = len(missed_jobs)

    return SimulationReport(
        algorithm=algorithm,
        num_processors=num_procs,
        horizon=horizon,
        total_utilization=total_u,
        schedulable=(misses == 0),
        deadline_misses=misses,
        preemptions=preemptions,
        migrations=migrations,
        event_jumps=event_jumps,
        events_processed=events_processed,
        proc_utilization=proc_util,
        avg_response_time=avg_resp,
        missed_jobs=missed_jobs,
    )
