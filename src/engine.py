import heapq
import math
from functools import reduce
from typing import List, Optional
from .metrics import SimulationReport, compute_metrics
from .models import Event, ExecutionSlice, Job, Task
from .schedulers import BaseScheduler

EPS = 1e-9


def compute_hyperperiod(tasks: List[Task]) -> float:
    periods = [int(round(t.t)) for t in tasks if math.isclose(t.t, round(t.t))]
    if len(periods) != len(tasks) or not periods:
        return max(t.t for t in tasks) * 5.0
    return float(reduce(math.lcm, periods))


def merge_slices(slices: List[ExecutionSlice]) -> List[ExecutionSlice]:
    """Funde fatias contiguas do mesmo job na mesma CPU (so afeta a visualizacao)."""
    merged: List[ExecutionSlice] = []
    last_by_proc = {}
    for sl in sorted(slices, key=lambda s: (s.proc_id, s.start)):
        prev = last_by_proc.get(sl.proc_id)
        if (prev is not None and prev.task_id == sl.task_id and prev.job_num == sl.job_num
                and abs(prev.end - sl.start) <= EPS):
            merged[merged.index(prev)] = prev = ExecutionSlice(
                sl.proc_id, prev.start, sl.end, sl.task_id, sl.job_num)
        else:
            prev = sl
            merged.append(sl)
        last_by_proc[sl.proc_id] = prev
    return sorted(merged, key=lambda s: (s.start, s.proc_id))


class DiscreteEventSimulator:
    def __init__(
        self,
        tasks: List[Task],
        num_processors: int,
        scheduler: BaseScheduler,
        horizon: Optional[float] = None,
        stop_on_miss: bool = False,
    ):
        if num_processors < 1:
            raise ValueError("O numero de processadores deve ser >= 1.")
        self.tasks = tasks
        self.m = num_processors
        self.scheduler = scheduler
        self.horizon = float(horizon) if horizon is not None else compute_hyperperiod(tasks)
        if not math.isfinite(self.horizon) or self.horizon < 0:
            raise ValueError("O horizonte deve ser finito e >= 0.")
        self.stop_on_miss = stop_on_miss

        self.events: List[Event] = []
        self._seq = 0
        self.ready_queue: List[Job] = []
        self.running: List[Optional[Job]] = [None] * self.m
        self.current_time = 0.0

        self.slices: List[ExecutionSlice] = []
        self.all_jobs: List[Job] = []
        self.event_jumps = 0
        self.events_processed = 0
        self.preemptions = 0
        self.migrations = 0
        self.event_log: List[str] = []

    def _push_event(self, time: float, priority_order: int, event_type: str,
                    job: Optional[Job] = None, completion_id: int = 0):
        t_rounded = time if event_type == "END" else round(time, 9)
        if t_rounded <= self.horizon:
            self._seq += 1
            heapq.heappush(
                self.events,
                Event(t_rounded, priority_order, self._seq, event_type, job, completion_id),
            )

    def _initialize(self):
        # O fim e um evento explicito, inclusive quando a fila ficaria vazia.
        self._push_event(self.horizon, 3, "END")
        for task in self.tasks:
            if task.offset < self.horizon:
                job = Job(
                    task=task,
                    job_num=1,
                    release=task.offset,
                    deadline=round(task.offset + task.d, 9),
                    remaining=task.c,
                )
                self.all_jobs.append(job)
                self._push_event(task.offset, 2, "RELEASE", job)

    def _is_valid_event(self, ev: Event) -> bool:
        if ev.event_type == "COMPLETION":
            return (ev.job is not None
                    and ev.completion_id == ev.job.valid_completion_id
                    and ev.job.completion_time is None)
        if ev.event_type == "DEADLINE_MISS":
            return ev.job is not None and ev.job.completion_time is None
        return True

    def run(self) -> SimulationReport:
        self._initialize()
        last_time = 0.0

        while self.events:
            # Remove eventos cancelados ANTES de avancar o relogio.
            while self.events and not self._is_valid_event(self.events[0]):
                heapq.heappop(self.events)
            if not self.events:
                break
            next_time = self.events[0].time
            if next_time > self.horizon + EPS:
                break

            dt = next_time - last_time

            # 1. Salto no tempo: contabiliza execucao no intervalo [last_time, next_time]
            if dt > 0:
                for p_id, job in enumerate(self.running):
                    if job is not None:
                        job.remaining = round(job.remaining - dt, 9)
                        if job.remaining < 0 and abs(job.remaining) <= EPS:
                            job.remaining = 0.0
                        self.slices.append(
                            ExecutionSlice(p_id, last_time, next_time, job.task_id, job.job_num)
                        )

            self.current_time = next_time
            last_time = next_time
            self.event_jumps += 1

            # 2. Processa todos os eventos que ocorrem exatamente em current_time
            abort = False
            # Os tempos ja estao normalizados; instantes distintos nao se agrupam.
            while self.events and self.events[0].time == self.current_time:
                ev = heapq.heappop(self.events)
                if not self._is_valid_event(ev):
                    continue
                self.events_processed += 1
                if self._handle_event(ev):
                    abort = True

            if abort and self.stop_on_miss:
                break

            # 3. Invoca o escalonador para alocar os processadores a partir de current_time
            if self.current_time < self.horizon:
                self._dispatch()

        self.slices = merge_slices(self.slices)

        return compute_metrics(
            algorithm=self.scheduler.name,
            tasks=self.tasks,
            num_procs=self.m,
            horizon=self.horizon,
            simulated_until=self.current_time,
            slices=self.slices,
            jobs=self.all_jobs,
            event_jumps=self.event_jumps,
            events_processed=self.events_processed,
            preemptions=self.preemptions,
            migrations=self.migrations,
        )

    def _handle_event(self, ev: Event) -> bool:
        job = ev.job
        if ev.event_type == "END":
            self.event_log.append(f"[t={self.current_time:g}] END")
        if ev.event_type == "COMPLETION" and job is not None:
            # Ignora eventos de termino invalidados por preempcao anterior (lazy deletion)
            if ev.completion_id == job.valid_completion_id and job.remaining <= EPS:
                job.remaining = 0.0
                job.completion_time = self.current_time
                for p_id in range(self.m):
                    if self.running[p_id] is job:
                        self.running[p_id] = None
                        break
                self.event_log.append(f"[t={self.current_time:g}] COMPLETION {job.label}")

        elif ev.event_type == "DEADLINE_MISS" and job is not None:
            if job.remaining > EPS:
                job.missed_deadline = True
                self.event_log.append(
                    f"[t={self.current_time:g}] DEADLINE_MISS {job.label} (restante={job.remaining:g})"
                )
                return True

        elif ev.event_type == "RELEASE" and job is not None:
            self.ready_queue.append(job)
            self.event_log.append(
                f"[t={self.current_time:g}] RELEASE {job.label} (C={job.task.c:g}, d={job.deadline:g})"
            )
            # Agenda verificacao de deadline deste job
            self._push_event(job.deadline, 1, "DEADLINE_MISS", job)

            # Agenda proximo job periodico desta tarefa
            next_r = round(job.release + job.task.t, 9)
            if next_r < self.horizon:
                next_job = Job(
                    task=job.task,
                    job_num=job.job_num + 1,
                    release=next_r,
                    deadline=round(next_r + job.task.d, 9),
                    remaining=job.task.c,
                )
                self.all_jobs.append(next_job)
                self._push_event(next_r, 2, "RELEASE", next_job)

        return False

    def _cpu_of(self, job: Job) -> Optional[int]:
        for p_id, j in enumerate(self.running):
            if j is job:
                return p_id
        return None

    def _dispatch(self):
        previously_running = [j for j in self.running if j is not None]
        active_jobs = previously_running + self.ready_queue

        if not active_jobs:
            self.running = [None] * self.m
            return

        chosen, remaining_ready = self.scheduler.select_jobs(active_jobs, self.m)
        self.ready_queue = remaining_ready

        # Afinidade: jobs que continuam rodando mantem a CPU; jobs retomados
        # preferem a ultima CPU usada (se livre); os demais pegam a primeira livre.
        new_running: List[Optional[Job]] = [None] * self.m
        unassigned: List[Job] = []

        for job in chosen:
            p_id = self._cpu_of(job)
            if p_id is not None:
                new_running[p_id] = job
            else:
                unassigned.append(job)

        leftover: List[Job] = []
        for job in unassigned:
            lp = job.last_proc
            if lp is not None and new_running[lp] is None:
                new_running[lp] = job
            else:
                leftover.append(job)

        for job in leftover:
            free_p = new_running.index(None)
            if job.last_proc is not None and job.last_proc != free_p:
                self.migrations += 1
            new_running[free_p] = job

        # Contabiliza preempcoes reais (estava rodando, saiu e ainda nao terminou)
        for old_job in previously_running:
            if not any(j is old_job for j in new_running) and old_job.remaining > EPS:
                self.preemptions += 1
                old_job.valid_completion_id += 1  # Invalida COMPLETION antigo

        # Atualiza estado dos processadores e agenda novos COMPLETIONs
        for p_id, job in enumerate(new_running):
            if job is not None:
                was_running_here = (self.running[p_id] is job)
                job.last_proc = p_id
                if not was_running_here:
                    job.valid_completion_id += 1
                    self._push_event(
                        self.current_time + job.remaining,
                        0,
                        "COMPLETION",
                        job,
                        job.valid_completion_id,
                    )

        self.running = new_running
