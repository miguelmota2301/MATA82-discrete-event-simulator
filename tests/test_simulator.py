import unittest
from src.engine import DiscreteEventSimulator
from src.models import Task
from src.schedulers import GlobalEDF, GlobalRM


def run(tasks, m, sched, horizon, **kw):
    sim = DiscreteEventSimulator(tasks, num_processors=m, scheduler=sched, horizon=horizon, **kw)
    return sim, sim.run()


class TestRealtimeDES(unittest.TestCase):
    def test_mono_edf_passes_rm_fails(self):
        # tau1=(2,5), tau2=(4,7), U=0.9714 <= 1: EDF escalona, RM perde (R2 = 8 > 7)
        tasks = [Task(1, 2.0, 5.0), Task(2, 4.0, 7.0)]
        _, rep_edf = run(tasks, 1, GlobalEDF(), 35)
        self.assertTrue(rep_edf.schedulable)
        _, rep_rm = run(tasks, 1, GlobalRM(), 35)
        self.assertFalse(rep_rm.schedulable)
        self.assertGreaterEqual(rep_rm.deadline_misses, 1)

    def test_mono_rm_schedulable_case(self):
        # (2,3),(1,4): R2 = 3 <= 4, logo o RM tambem escalona
        tasks = [Task(1, 2.0, 3.0), Task(2, 1.0, 4.0)]
        _, rep = run(tasks, 1, GlobalRM(), 12)
        self.assertTrue(rep.schedulable)

    def test_multi_edf_passes_rm_fails(self):
        tasks = [Task(1, 1.0, 2.0), Task(2, 1.0, 2.0), Task(3, 4.0, 6.0)]
        _, rep_edf = run(tasks, 2, GlobalEDF(), 6)
        self.assertTrue(rep_edf.schedulable)
        _, rep_rm = run(tasks, 2, GlobalRM(), 6)
        self.assertFalse(rep_rm.schedulable)

    def test_dhall_effect_both_fail(self):
        # U ~ 1.31 < 2, mas a tarefa pesada (deadline 11) fica atras das leves
        tasks = [Task(1, 2.0, 10.0), Task(2, 2.0, 10.0), Task(3, 10.0, 11.0)]
        _, rep_edf = run(tasks, 2, GlobalEDF(), 110)
        _, rep_rm = run(tasks, 2, GlobalRM(), 110)
        self.assertFalse(rep_edf.schedulable)
        self.assertFalse(rep_rm.schedulable)

    def test_dhall_result_independent_of_task_ids(self):
        tasks = [Task(3, 2.0, 10.0), Task(2, 2.0, 10.0), Task(1, 10.0, 11.0)]
        _, rep_edf = run(tasks, 2, GlobalEDF(), 110)
        self.assertFalse(rep_edf.schedulable)

    def test_event_jumping_skips_idle_time(self):
        tasks = [Task(1, 1.0, 1000.0)]
        _, rep = run(tasks, 1, GlobalEDF(), 1000)
        self.assertTrue(rep.schedulable)
        self.assertEqual(rep.event_jumps, 3)  # t=0, t=1, t=1000

    def test_large_horizon_few_jumps(self):
        _, rep = run([Task(1, 1.0, 1000.0)], 1, GlobalEDF(), 1_000_000)
        self.assertEqual(rep.event_jumps, 2001)

    def test_preemption_counted(self):
        # tau2 (d=4) e interrompida pela liberacao de tau1 em t=1 (d=2)
        tasks = [Task(1, 1.0, 10.0, d=2.0, offset=1.0), Task(2, 3.0, 10.0, d=4.0)]
        _, rep = run(tasks, 1, GlobalEDF(), 10)
        self.assertEqual(rep.preemptions, 1)
        self.assertTrue(rep.schedulable)

    def test_offset_delays_first_release(self):
        _, rep = run([Task(1, 1.0, 5.0, offset=3.0)], 1, GlobalEDF(), 10)
        self.assertEqual(rep.avg_response_time[1], 1.0)
        self.assertEqual(rep.event_jumps, 4)  # t=3 (rel), 4 (fim), 8 (D1 + rel), 9 (fim)

    def test_stop_on_miss_halts_early(self):
        tasks = [Task(1, 3.0, 3.0), Task(2, 3.0, 3.0)]
        sim, rep = run(tasks, 1, GlobalEDF(), 30, stop_on_miss=True)
        self.assertFalse(rep.schedulable)
        self.assertLess(sim.current_time, 30)

    def test_affinity_no_unneeded_migration(self):
        # Um job preemptado deve voltar para a CPU em que rodava quando ela esta livre
        tasks = [Task(1, 2.0, 10.0, d=10.0), Task(2, 5.0, 20.0, d=20.0),
                 Task(3, 1.0, 20.0, d=3.0, offset=1.0)]
        _, rep = run(tasks, 2, GlobalEDF(), 20)
        self.assertEqual(rep.migrations, 0)

    def test_unfinished_task_has_no_response_time(self):
        tasks = [Task(1, 3.0, 3.0), Task(2, 3.0, 3.0)]
        _, rep = run(tasks, 1, GlobalEDF(), 3)
        self.assertIsNone(rep.avg_response_time[2])

    def test_slices_are_merged(self):
        tasks = [Task(1, 4.0, 20.0), Task(2, 1.0, 1.0, d=1.0, offset=0.0)]
        sim, _ = run(tasks, 1, GlobalEDF(), 1)
        self.assertLessEqual(len(sim.slices), 1)


if __name__ == "__main__":
    unittest.main()
