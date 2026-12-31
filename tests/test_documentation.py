"""Check repository links, notebook hygiene and the flags in command examples."""
import json
from pathlib import Path
import re
import shlex
import unittest
from urllib.parse import unquote, urlsplit

from deepfisik.commands import classification, regression

ROOT = Path(__file__).resolve().parents[1]


def guides():
    for path in sorted([*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("notebooks/*.md")]):
        yield path, path.read_text(encoding="utf-8")
    for path in sorted(ROOT.glob("notebooks/*.ipynb")):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "markdown":
                yield path, "".join(cell["source"])


class DocumentationTests(unittest.TestCase):
    def test_local_links_and_headings(self):
        for path, text in guides():
            for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                with self.subTest(page=path.name, destination=link):
                    url = urlsplit(link)
                    if url.scheme in ("https", "http"):
                        continue
                    target = (path.parent / unquote(url.path)).resolve() if url.path else path
                    self.assertTrue(target.exists(), str(target))
                    target.relative_to(ROOT)
                    if url.fragment:
                        titles = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                        anchors = [re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-") for t in titles]
                        self.assertIn(url.fragment, anchors)

    def test_command_line_examples_parse(self):
        parsers = {"classification": classification.build_parser(), "regression": regression.build_parser()}
        checked = set()
        for path, text in guides():
            for line in text.splitlines():
                if not line.startswith(("deepfisik ", "torchrun ")):
                    continue
                words = shlex.split(line)
                command = words[words.index("deepfisik") + 1:]
                if command[0] in parsers:
                    with self.subTest(page=path.name, command=line):
                        parsers[command[0]].parse_args(command[1:])
                        checked.add(tuple(command[:2]))
        for task in parsers:
            for action in ("train", "predict", "calibrate", "finetune"):
                self.assertIn((task, action), checked)

    def test_notebooks_are_portable_and_unexecuted(self):
        for path in ROOT.glob("notebooks/*.ipynb"):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(notebook["metadata"]["kernelspec"]["name"], "python3")
            for i, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])
                    compile("".join(cell["source"]), f"{path.name} cell {i}", "exec")

    def test_environment_files_differ_only_by_device(self):
        cpu = (ROOT / "environment-cpu.yml").read_text()
        gpu = (ROOT / "environment-gpu.yml").read_text()
        self.assertEqual(cpu.replace("deepfisik-cpu", "deepfisik-gpu").replace("cpu", "cu126"), gpu)


if __name__ == "__main__":
    unittest.main()
