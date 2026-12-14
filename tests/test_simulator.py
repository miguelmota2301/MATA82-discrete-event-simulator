import unittest
from src.engine import DiscreteEventSimulator
from src.models import Task
from src.schedulers import GlobalEDF, GlobalRM


class TracedSimulator(DiscreteEventSimulator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observed_events = []

    def _handle_event(self, event):
        self.observed_events.append((self.current_time, event.event_type))
        return super()._handle_event(event)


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
        self.assertEqual(rep.event_jumps, 5)  # t=3, 4, 8, 9 e END em 10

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

    def test_horizon_accounts_for_running_jobs_on_all_cpus(self):
        for scheduler in (GlobalEDF(), GlobalRM()):
            with self.subTest(scheduler=scheduler.name):
                sim, rep = run([Task(1, 10, 100), Task(2, 20, 100)],
                               2, scheduler, 5)
                self.assertEqual(sim.current_time, 5)
                self.assertEqual(rep.simulated_until, 5)
                self.assertEqual(rep.proc_utilization, {0: 1.0, 1: 1.0})
                self.assertEqual([(s.start, s.end) for s in sim.slices], [(0, 5), (0, 5)])
                self.assertEqual([j.remaining for j in sim.all_jobs], [5, 15])
                self.assertTrue(all(j.completion_time is None for j in sim.all_jobs))
                self.assertEqual(rep.event_jumps, 2)

    def test_cancelled_completion_does_not_advance_clock(self):
        # J2 previa terminar em 3; a preempcao muda sua conclusao para 4.
        tasks = [Task(1, 1, 100, d=1, offset=1), Task(2, 3, 100, d=10)]
        sim = TracedSimulator(tasks, 1, GlobalEDF(), horizon=12)
        rep = sim.run()
        times = sorted(set(t for t, _ in sim.observed_events))
        self.assertEqual(times, [0, 1, 2, 4, 12])
        self.assertEqual(rep.event_jumps, len(times))
        self.assertEqual(rep.events_processed, 5)
        self.assertEqual(rep.preemptions, 1)
        self.assertEqual(rep.avg_response_time, {1: 1.0, 2: 4.0})

    def test_large_times_do_not_merge_distinct_releases(self):
        tasks = [Task(1, 1, 1000, offset=1_000_000),
                 Task(2, 0.25, 1000, d=0.25, offset=1_000_000.5)]
        sim = TracedSimulator(tasks, 1, GlobalEDF(), horizon=1_000_002)
        rep = sim.run()
        self.assertIn((1_000_000.5, "RELEASE"), sim.observed_events)
        self.assertEqual(rep.avg_response_time, {1: 1.25, 2: 0.25})
        self.assertEqual(rep.deadline_misses, 0)
        self.assertEqual(rep.preemptions, 1)
        self.assertEqual(rep.event_jumps, 5)

    def test_completion_at_deadline_and_horizon_is_not_a_miss(self):
        sim, rep = run([Task(1, 5, 5)], 1, GlobalEDF(), 5)
        self.assertEqual(sim.all_jobs[0].completion_time, 5)
        self.assertEqual(rep.deadline_misses, 0)
        self.assertEqual(rep.proc_utilization, {0: 1.0})
        self.assertEqual(rep.event_jumps, 2)

    def test_idle_tail_reaches_horizon_without_false_execution(self):
        sim, rep = run([Task(1, 1, 100)], 1, GlobalEDF(), 5)
        self.assertEqual(sim.current_time, 5)
        self.assertEqual(rep.proc_utilization, {0: 0.2})
        self.assertEqual([(s.start, s.end) for s in sim.slices], [(0, 1)])
        self.assertEqual(rep.event_jumps, 3)

    def test_stop_on_miss_uses_observed_duration_for_utilization(self):
        sim, rep = run([Task(1, 3, 3), Task(2, 3, 3)], 1,
                       GlobalEDF(), 30, stop_on_miss=True)
        self.assertEqual(rep.horizon, 30)
        self.assertEqual(rep.simulated_until, 3)
        self.assertEqual(rep.proc_utilization, {0: 1.0})
        self.assertFalse(any("END" in line for line in sim.event_log))

    def test_zero_horizon_has_no_execution(self):
        sim, rep = run([Task(1, 1, 5)], 1, GlobalEDF(), 0)
        self.assertEqual(rep.simulated_until, 0)
        self.assertEqual(rep.proc_utilization, {0: 0.0})
        self.assertEqual(sim.slices, [])

    def test_fractional_horizon_is_not_rounded_away(self):
        horizon = 0.1234567894
        sim, rep = run([Task(1, 1, 100)], 1, GlobalEDF(), horizon)
        self.assertEqual(sim.current_time, horizon)
        self.assertEqual(sim.slices[0].end, horizon)
        self.assertEqual(rep.proc_utilization, {0: 1.0})


if __name__ == "__main__":
    unittest.main()
