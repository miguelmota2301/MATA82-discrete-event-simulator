import unittest
from src.engine import DiscreteEventSimulator
from src.models import Task
from src.schedulers import GlobalEDF, GlobalRM


class TestRealtimeDES(unittest.TestCase):
    def test_mono_edf_passes_rm_fails(self):
        # Caso 1: tau1=(2,3), tau2=(1,4), U=0.9167 <= 1
        tasks = [Task(1, 2.0, 3.0), Task(2, 1.0, 4.0)]

        sim_edf = DiscreteEventSimulator(tasks, num_processors=1, scheduler=GlobalEDF(), horizon=12)
        rep_edf = sim_edf.run()
        self.assertTrue(rep_edf.schedulable)
        self.assertEqual(rep_edf.deadline_misses, 0)

        sim_rm = DiscreteEventSimulator(tasks, num_processors=1, scheduler=GlobalRM(), horizon=12)
        rep_rm = sim_rm.run()
        self.assertFalse(rep_rm.schedulable)
        self.assertGreaterEqual(rep_rm.deadline_misses, 1)

    def test_multi_edf_passes_rm_fails(self):
        # Caso 2 (m=2): tau1=(1,2), tau2=(1,2), tau3=(4,6)
        tasks = [Task(1, 1.0, 2.0), Task(2, 1.0, 2.0), Task(3, 4.0, 6.0)]

        rep_edf = DiscreteEventSimulator(tasks, num_processors=2, scheduler=GlobalEDF(), horizon=6).run()
        self.assertTrue(rep_edf.schedulable)

        rep_rm = DiscreteEventSimulator(tasks, num_processors=2, scheduler=GlobalRM(), horizon=6).run()
        self.assertFalse(rep_rm.schedulable)

    def test_dhall_effect_both_fail(self):
        # Caso 3 (m=2): tau1=(1,3), tau2=(1,3), tau3=(3,3) -> Efeito Dhall
        tasks = [Task(1, 1.0, 3.0), Task(2, 1.0, 3.0), Task(3, 3.0, 3.0)]

        rep_edf = DiscreteEventSimulator(tasks, num_processors=2, scheduler=GlobalEDF(), horizon=3).run()
        rep_rm = DiscreteEventSimulator(tasks, num_processors=2, scheduler=GlobalRM(), horizon=3).run()

        self.assertFalse(rep_edf.schedulable)
        self.assertFalse(rep_rm.schedulable)

    def test_event_jumping_skips_idle_time(self):
        # Tarefa de periodo grande (1, 1000) deve gerar pouquissimos saltos de evento
        tasks = [Task(1, 1.0, 1000.0)]
        rep = DiscreteEventSimulator(tasks, num_processors=1, scheduler=GlobalEDF(), horizon=1000).run()
        self.assertTrue(rep.schedulable)
        # Apenas t=0 (release), t=1 (completion), t=1000 (deadline check) = 3 saltos!
        self.assertEqual(rep.event_jumps, 3)


if __name__ == "__main__":
    unittest.main()
