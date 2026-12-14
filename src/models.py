from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Task:
    id: int
    c: float          # Tempo de execucao (WCET)
    t: float          # Periodo
    d: Optional[float] = None  # Deadline relativo (None -> implicito d == t)
    offset: float = 0.0        # Instante inicial de liberacao

    def __post_init__(self):
        if self.c <= 0 or self.t <= 0:
            raise ValueError(f"Tarefa {self.id}: C e T devem ser positivos.")
        if self.d is None:
            object.__setattr__(self, "d", self.t)
        if self.d <= 0:
            raise ValueError(f"Tarefa {self.id}: D deve ser positivo.")

    @property
    def utilization(self) -> float:
        return self.c / self.t


@dataclass(eq=False)
class Job:
    task: Task
    job_num: int
    release: float
    deadline: float
    remaining: float
    valid_completion_id: int = 0
    last_proc: Optional[int] = None
    completion_time: Optional[float] = None
    missed_deadline: bool = False

    @property
    def task_id(self) -> int:
        return self.task.id

    @property
    def label(self) -> str:
        return f"J{self.task_id},{self.job_num}"


@dataclass(order=True)
class Event:
    time: float
    # Ordem deterministica no mesmo instante:
    # 0 = COMPLETION (libera CPU antes de checar misses/releases)
    # 1 = DEADLINE_MISS (verifica se job pendente estourou o prazo)
    # 2 = RELEASE (chegada de novo job)
    # 3 = END (fim do horizonte apos conclusoes e verificacoes de deadline)
    priority_order: int
    seq: int
    event_type: str = field(compare=False)
    job: Optional[Job] = field(default=None, compare=False)
    completion_id: int = field(default=0, compare=False)


@dataclass(frozen=True)
class ExecutionSlice:
    proc_id: int
    start: float
    end: float
    task_id: int
    job_num: int
