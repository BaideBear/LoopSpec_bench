import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from bench.common import ROOT, write_json


class WorkerOwnershipTests(unittest.TestCase):
    def test_concurrent_and_later_workers_do_not_execute_a_job_twice(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "local/tmp") as name:
            directory = Path(name)
            path = directory / "job.json"
            job = {"id": "ownership-test", "method": "wfd", "output": str(directory / "output.jsonl")}
            write_json(path, job)
            code = '''
import os, sys, time
from pathlib import Path
from bench.common import read_json, write_json
import bench.worker as worker
path=Path(sys.argv[1])
def execute(job):
    status=Path(job['output']).with_suffix('.status.json')
    write_json(status,{'job':job,'status':'running','pid':os.getpid()})
    (path.parent/'started').write_text('ready')
    time.sleep(1)
    with (path.parent/'executions').open('a') as stream: stream.write('one\\n')
    write_json(status,{'job':job,'status':'ok'})
worker.run_job=execute
worker.execute_once(read_json(path))
'''
            command = [sys.executable, "-c", code, str(path)]
            first = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 5
                while not (directory / "started").exists() and time.monotonic() < deadline:
                    self.assertIsNone(first.poll())
                    time.sleep(.01)
                self.assertTrue((directory / "started").exists())
                second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=10)
                self.assertEqual(second.returncode, 0, second.stderr)
                self.assertIn("Already owned", second.stdout)
                stdout, stderr = first.communicate(timeout=10)
                self.assertEqual(first.returncode, 0, stderr)
                later = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=10)
                self.assertEqual(later.returncode, 0, later.stderr)
                self.assertIn("skipping duplicate", later.stdout)
                self.assertEqual((directory / "executions").read_text().splitlines(), ["one"])
                # A killed worker can leave "running" metadata after releasing its OS lock.
                # The finished first child supplies a real PID known to be gone.
                write_json(directory / "output.status.json", {"job": job, "status": "running", "pid": first.pid})
                recovered = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=10)
                self.assertEqual(recovered.returncode, 0, recovered.stderr)
                self.assertEqual((directory / "executions").read_text().splitlines(), ["one", "one"])
            finally:
                if first.poll() is None:
                    first.terminate()
                    first.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
