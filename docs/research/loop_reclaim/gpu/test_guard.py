"""CPU-only tests of the polling/exit race. Does not launch a GPU task."""
from subprocess import TimeoutExpired
import unittest
from unittest.mock import Mock,call,patch

import guard


class Monitor(unittest.TestCase):
    def child(self,status):
        job=Mock(pid=123,returncode=status)
        job.poll.return_value=status
        return job

    def test_timeout_live_fails_closed(self):
        with patch.object(guard,"inspect",side_effect=TimeoutExpired("nvidia-smi",5)) as check:
            with self.assertRaises(TimeoutExpired):
                guard.monitor("root","uuid",self.child(None))
            check.assert_called_once_with("root","uuid",123)

    def test_timeout_dead_requires_fresh_idle_check(self):
        for status in (0,3):
            job=self.child(status)
            with patch.object(guard,"inspect",side_effect=[TimeoutExpired("nvidia-smi",5),None]) as check:
                guard.monitor("root","uuid",job)
                self.assertEqual(check.call_args_list,[call("root","uuid",123),call("root","uuid")])
                self.assertEqual(job.returncode,status)

    def test_timeout_dead_second_failure_propagates(self):
        for err in (TimeoutExpired("nvidia-smi",5),RuntimeError("busy")):
            with patch.object(guard,"inspect",side_effect=[TimeoutExpired("nvidia-smi",5),err]):
                with self.assertRaises(type(err)):
                    guard.monitor("root","uuid",self.child(0))

    def test_conflict_is_fatal_even_at_exit(self):
        with patch.object(guard,"inspect",side_effect=RuntimeError("busy")):
            with self.assertRaises(RuntimeError):
                guard.monitor("root","uuid",self.child(0))


if __name__=="__main__":
    unittest.main()
