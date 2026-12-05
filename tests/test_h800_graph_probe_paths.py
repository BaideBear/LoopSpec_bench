import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import run_h800_graph_probe as driver


class H800ResearchPathTests(TestCase):
    def test_output_must_satisfy_both_experiment_and_project_write_roots(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            repo = root / "research/repo"
            repo.mkdir(parents=True)
            (root / "execution-environment.json").write_text(json.dumps({"CUDA_HOME": str(root / "toolchain")}))
            for valid, output in ((False, root / "research/results/case"),
                                  (True, repo / "results/case")):
                argv = ["driver", "--root", str(root), "--", "--output", str(output),
                        "--gpu", "0", "--batch", "1"]
                with patch.object(driver, "ROOT", repo), patch("sys.argv", argv), \
                     patch.object(driver, "write_json") as write, \
                     patch.object(driver, "git_revision", return_value="frozen-source"), \
                     patch.object(driver.os, "execve") as execute:
                    if not valid:
                        with self.assertRaises(ValueError):
                            driver.main()
                        write.assert_not_called()
                        execute.assert_not_called()
                    else:
                        driver.main()
                        executable, command, environment = execute.call_args.args
                        self.assertEqual(executable, str(root / "runtime/.venvs/loopspec/bin/python"))
                        self.assertEqual(command[command.index("--source-run") + 1], str(root))
                        self.assertEqual(environment["CUDA_HOME"], str(root / "toolchain"))
                        self.assertEqual(environment["PYTHONPATH"].split(":")[0], str(repo))
                        self.assertTrue(write.call_args.args[0].is_relative_to(repo / "results"))
