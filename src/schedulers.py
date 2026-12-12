from abc import ABC, abstractmethod
from typing import List, Tuple
from .models import Job


class BaseScheduler(ABC):
    name: str = "Base"

    @abstractmethod
    def priority_key(self, job: Job) -> Tuple:
        """Retorna uma tupla onde valores MENORES indicam MAIOR prioridade."""
        raise NotImplementedError

    def select_jobs(self, active_jobs: List[Job], num_procs: int) -> Tuple[List[Job], List[Job]]:
        ordered = sorted(active_jobs, key=self.priority_key)
        return ordered[:num_procs], ordered[num_procs:]


class GlobalEDF(BaseScheduler):
    name = "Global EDF"

    def priority_key(self, job: Job) -> Tuple:
        # Menor deadline absoluto primeiro; desempate por release e ID da tarefa
        return (job.deadline, job.release, job.task_id, job.job_num)


class GlobalRM(BaseScheduler):
    name = "Global RM"

    def priority_key(self, job: Job) -> Tuple:
        # Menor periodo (T) primeiro; desempate por ID da tarefa e numero do job
        return (job.task.t, job.task_id, job.job_num)
