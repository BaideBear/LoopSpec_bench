from pathlib import Path
import tempfile
import unittest

from bench.a800_report import ROOT, SECTIONS, markers, render_section, update_section


class A800ReportTests(unittest.TestCase):
    def test_replacing_one_experiment_preserves_every_other_section(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "local/tmp") as directory:
            path = Path(directory) / "report.md"
            chunks = {}
            for section in SECTIONS:
                begin, end = markers(section)
                chunks[section] = f"{begin}\noriginal {section}\n{end}"
            before = "introduction\n" + "\n".join(chunks.values()) + "\nfooter\n"
            for target in SECTIONS:
                with self.subTest(target=target):
                    path.write_text(before)
                    update_section(target, "# Source\n\n## Results\n\n| value |\n| 42 |", path)
                    after = path.read_text()
                    self.assertIn("### Results", after)
                    self.assertIn("| 42 |", after)
                    self.assertTrue(after.startswith("introduction\n"))
                    self.assertTrue(after.endswith("\nfooter\n"))
                    for section, chunk in chunks.items():
                        if section != target:
                            self.assertIn(chunk, after)
                    update_section(target, "# Source\n\n## Results\n\n| value |\n| 42 |", path)
                    self.assertEqual(path.read_text(), after)

    def test_bad_boundaries_never_write_the_report(self):
        begin, end = markers("latency")
        with tempfile.TemporaryDirectory(dir=ROOT / "local/tmp") as directory:
            path = Path(directory) / "report.md"
            for text in ("missing markers", begin, end + begin, begin + begin + end, begin + end + end):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        update_section("latency", "replacement", path)
                    self.assertEqual(path.read_text(), text)

    def test_nested_headings_preserve_code_comments(self):
        text = "# Source\n\n## Results\n\n```bash\n# comment\n## another comment\n```\n\n### Detail\n"
        rendered = render_section("graph", text)
        self.assertIn("### Results", rendered)
        self.assertIn("#### Detail", rendered)
        self.assertIn("```bash\n# comment\n## another comment\n```", rendered)
        self.assertNotIn("# Source", rendered)
