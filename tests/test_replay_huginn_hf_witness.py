from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch

from bench.common import digest
from scripts import replay_huginn_hf_witness as replay
from scripts.replay_huginn_hf_witness import replay_forced_prefix, verify_reference_checkout

try:
    import torch
except ModuleNotFoundError:
    torch = None


class HuginnHFCheckoutTests(TestCase):
    @staticmethod
    def git(repo, *args):
        return check_output(["git", "-C", str(repo), "-c", "user.name=Test",
                             "-c", "user.email=test@example.com", *args], text=True).strip()

    def test_missing_wrong_and_dirty_compatibility_checkouts_fail_without_cuda(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory).resolve()
            path = repo / "third_party" / "wfd"
            path.mkdir(parents=True)
            self.git(repo, "init", "-q")
            self.git(path, "init", "-q")
            self.git(path, "commit", "--allow-empty", "-qm", "compatibility release")
            pin = self.git(path, "rev-parse", "HEAD")
            relative = str(path.relative_to(repo))
            self.git(repo, "update-index", "--add", "--cacheinfo", f"160000,{pin},{relative}")
            self.git(repo, "commit", "-qm", "pin compatibility release")
            with patch.object(replay, "ROOT", repo), patch.object(replay, "UPSTREAM", {"wfd": path}):
                self.assertEqual(verify_reference_checkout(), pin)
                (path / "untracked.txt").touch()
                with self.assertRaisesRegex(ValueError, "clean, pinned WaveFront"):
                    verify_reference_checkout()
                self.git(path, "add", "untracked.txt")
                self.git(path, "commit", "-qm", "different release")
                with self.assertRaisesRegex(ValueError, "clean, pinned WaveFront"):
                    verify_reference_checkout()
                (path / ".git").rename(repo / "hidden-git")
                with self.assertRaisesRegex(ValueError, "Missing WaveFront compatibility checkout"):
                    verify_reference_checkout()


@skipIf(torch is None, "requires torch")
class HuginnHFForcedPrefixTests(TestCase):
    prompt, frozen = (8, 9), (0, 1, 0, 1)

    class Reference:
        def __init__(self):
            self.inputs = []
            self.outputs = []

        def generate(self, ids, *, budget, choose_token):
            current = ids
            for step in range(budget):
                self.inputs.append(current)
                greedy = {0: 1, 1: 0, 2: 1}[step]
                logits = torch.tensor([[0., 0.]], dtype=torch.bfloat16)
                logits[0, greedy] = 2 - step / 2
                chosen = choose_token(logits, step)
                self.outputs.append(int(chosen))
                current = (int(chosen),)
            return {"token_ids": [self.outputs]}

    def difference(self, index=2):
        return dict(index=index, prefix_tokens=2 + index,
                    prefix_sha256=digest(self.prompt + self.frozen[:index]), actual=1, expected=0)

    def test_forces_only_inputs_before_the_readout(self):
        ref = self.Reference()
        result, tensors = replay_forced_prefix(ref, self.prompt, self.frozen, self.difference())
        self.assertEqual(ref.inputs, [self.prompt, (0,), (1,)])
        self.assertEqual(ref.outputs, [0, 1, 1])
        self.assertEqual((result["forced_generated_tokens"], result["first_natural_disagreement"]), (2, 0))
        self.assertEqual((result["hf_argmax"], result["matches_shared"], result["matches_frozen"]), (1, True, False))
        self.assertEqual(tensors["hf_logits"].tolist(), [0., 1.])
        self.assertEqual(result["shared_minus_frozen_logit"], 1.)

    def test_first_token_is_never_forced_and_wrong_prefix_is_rejected(self):
        ref = self.Reference()
        result, _ = replay_forced_prefix(ref, self.prompt, self.frozen, self.difference(index=0))
        self.assertEqual(ref.inputs, [self.prompt])
        self.assertEqual(result["hf_argmax"], 1)
        self.assertIsNone(result["first_natural_disagreement"])
        with self.assertRaisesRegex(ValueError, "witnessed prefix"):
            replay_forced_prefix(ref, self.prompt, self.frozen, dict(self.difference(), prefix_sha256="invalid"))
