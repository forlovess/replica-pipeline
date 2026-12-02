import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import automation, image_edit, still_qa
from replica_pipeline.vlm_review import write_json


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class CodexImageTests(unittest.TestCase):
    thread_id = "01a230a7-dba0-7140-ac34-821c0e49d138"

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.generated = self.root / ".codex/generated_images"
        self.generated.mkdir(parents=True)
        self.session = self.generated / self.thread_id
        self.image = self.root / "reference.png"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=32x48:d=1",
                        "-frames:v", "1", str(self.image)], check=True)
        self.output = self.root / "output"
        self.cli = self.root / "codex"
        env = patch.dict(os.environ, {"HOME": str(self.root), "PATH": f"{self.root}{os.pathsep}{os.environ['PATH']}",
                                      "OPENAI_API_KEY": "", "REPLICA_IMAGE_KEY": ""})
        env.start()
        self.addCleanup(env.stop)

    def fake_codex(self, body):
        self.cli.write_text("#!/usr/bin/env python3\n"
                            "import json\nimport sys\nimport shutil\nfrom pathlib import Path\n"
                            f"image = Path({str(self.image)!r})\n"
                            f"root = Path({str(self.generated)!r})\n"
                            f"thread_id = {self.thread_id!r}\n"
                            'session = root / thread_id\nsession.mkdir()\n'
                            'reply = Path(sys.argv[sys.argv.index("-o") + 1])\n'
                            'if "--json" in sys.argv:\n'
                            '    print(json.dumps({"type": "thread.started", "thread_id": thread_id}))\n' + body)
        self.cli.chmod(0o755)

    def test_auto_uses_codex_without_image_key(self):
        self.fake_codex(
            'assert sys.argv[1] == "exec" and sys.argv[-1] == "-"\n'
            'assert sys.argv.count("-i") == 2 and str(image) in sys.argv\n'
            'prompt = sys.stdin.read()\n'
            'assert "Edit the source frame" in prompt and "absolute path" in prompt\n'
            'other = root / "unrelated-session"\nother.mkdir()\nshutil.copyfile(image, other / "out.png")\n'
            'out = session / "exec 1.png"\nshutil.copyfile(image, out)\n'
            'shutil.copyfile(image, session / "exec-2.png")\n'
            'print(json.dumps({"type": "item.completed", "item": {"type": "agent_message",'
            ' "text": f"Saved it here: [image](`{out}`)."}}))\n')
        evidence, provider = image_edit.edit_image([self.image, self.image], "Edit the source frame", self.output)
        self.assertEqual(provider, "codex:image_gen")
        self.assertEqual(evidence["generated_image_path"], str(self.session / "exec 1.png"))
        self.assertEqual(evidence["ignored_image_paths"], [str(self.session / "exec-2.png")])
        self.assertIn("Saved it here", evidence["reply_text"])
        self.assertEqual(evidence["image_sha256"], hashlib.sha256(self.image.read_bytes()).hexdigest())
        self.assertEqual(self.output.read_bytes(), self.image.read_bytes())

    def test_invalid_reply_falls_back_to_newest_image_in_its_thread(self):
        self.fake_codex('import time\nshutil.copyfile(image, session / "older.png")\ntime.sleep(.02)\n'
                        'shutil.copyfile(image, session / "fresh.png")\n'
                        'other = root / "unrelated-session"\nother.mkdir()\n'
                        'shutil.copyfile(image, other / "latest.png")\nreply.write_text(str(other / "latest.png"))\n')
        evidence, _ = image_edit.edit_image([self.image], "Make an image", self.output, provider="codex")
        self.assertEqual(evidence["generated_image_path"], str(self.session / "fresh.png"))
        self.assertEqual(evidence["ignored_image_paths"], [str(self.session / "older.png")])

    def test_codex_still_is_normalized_and_bound_to_provenance(self):
        film = self.root / "film"
        write_json(film / "qa/source.json", {"path": str(self.image), "duration": 3})
        write_json(film / "qa/SIZE-LOCK.json", {"source": "first_frame"})
        write_json(film / "qa/PRODUCT-REFS.json", {"clean": [str(self.image)]})
        self.fake_codex('out = session / "fresh.png"\nshutil.copyfile(image, out)\nreply.write_text(str(out))\n')
        generated = automation._draw_still(film, {"id": "S01", "t0": 0, "t1": 3}, "first", "", provider="auto")
        still = film / "first-frames/h3/S01-first.jpg"
        self.assertEqual(still_qa.probe_image(still)["width"], 720)
        self.assertEqual(still_qa.probe_image(still)["height"], 1280)
        raw = json.loads((film / generated["raw"]["path"]).read_text())
        self.assertEqual(raw["provider"], "codex:image_gen")
        self.assertEqual(raw["response"]["generated_image_path"], str(self.session / "fresh.png"))
        self.assertEqual(raw["response"]["image_sha256"], hashlib.sha256(self.image.read_bytes()).hexdigest())

    def test_rejects_unscoped_stale_symlinked_and_corrupt_outputs(self):
        stale = self.generated / "stale.png"
        shutil.copyfile(self.image, stale)
        cases = [
            'shutil.copyfile(image, session / "a.png")\n'
            'print(json.dumps({"type": "thread.started", "thread_id": "another-thread"}))\n',
            'stale = root / "stale.png"\nstale.touch()\nreply.write_text(str(stale))\n',
            'out = session / "link.png"\nout.symlink_to(image)\nreply.write_text(str(out))\n',
            'out = session / "bad.png"\nout.write_bytes(b"bad image")\nreply.write_text(str(out))\n',
        ]
        for body in cases:
            with self.subTest(body=body):
                self.output.unlink(missing_ok=True)
                self.fake_codex(body)
                with self.assertRaisesRegex(RuntimeError, "Codex image_gen"):
                    image_edit.edit_image([self.image], "Make an image", self.output)
                self.assertFalse(self.output.exists())
                shutil.rmtree(self.session)

    def test_failed_draw_saves_reply_and_unusable_image_paths(self):
        film = self.root / "film"
        write_json(film / "qa/source.json", {"path": str(self.image), "duration": 3})
        write_json(film / "qa/SIZE-LOCK.json", {"source": "first_frame"})
        write_json(film / "qa/PRODUCT-REFS.json", {"clean": [str(self.image)]})
        self.fake_codex('out = session / "bad.png"\nout.write_bytes(b"bad image")\n'
                        'reply.write_text(f"![Generated]({out})")\n')
        with self.assertRaisesRegex(automation.StageFailure, "Codex image_gen"):
            automation._draw_still(film, {"id": "S01", "t0": 0, "t1": 3}, "first", "", provider="codex")
        raw = next((film / "qa/vlm-raw").glob("S01-*-image-first.json"))
        response = json.loads(raw.read_text())["response"]
        self.assertIn("![Generated]", response["reply_text"])
        self.assertIsNone(response["generated_image_path"])
        self.assertEqual(response["ignored_image_paths"], [str(self.session / "bad.png")])

    def test_auto_uses_openai_with_image_key(self):
        with patch.dict(os.environ, {"REPLICA_IMAGE_KEY": "fake-key"}), \
                patch.object(image_edit.urllib.request, "urlopen") as request, \
                patch.object(image_edit.json, "load", return_value={"data": [{"b64_json": "aW1hZ2U="}]}):
            _, provider = image_edit.edit_image([self.image], "Make an image", self.output)
        request.assert_called_once()
        self.assertTrue(provider.startswith("openai:"))
        self.assertEqual(self.output.read_bytes(), b"image")
