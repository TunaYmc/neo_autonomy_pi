"""Isolated setup control-flow tests; no packages are installed."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'setup_pi.sh'


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        shutil.copy(SCRIPT, self.root / 'setup_pi.sh')
        (self.root / 'bin').mkdir()
        (self.root / 'models').mkdir()
        (self.root / 'models/yolov8n.pt').touch()
        (self.root / 'venv/bin').mkdir(parents=True)
        for name, body in [('dpkg', 'exit 0'), ('uname', 'echo aarch64'), ('scrcpy', "echo 'scrcpy 2.1'"),
                           ('sudo', 'exit 1')]:
            self.stub(self.root / 'bin' / name, body)
        for name in ('python', 'pip'):
            self.stub(self.root / 'venv/bin' / name, 'exit 0')
        self.env = dict(os.environ, PATH=str(self.root / 'bin') + ':/usr/bin:/bin')

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def stub(path, body):
        path.write_text('#!/bin/sh\n' + body + '\n')
        path.chmod(0o755)

    def run_setup(self):
        return subprocess.run(['/bin/bash', str(self.root / 'setup_pi.sh')], env=self.env,
                              capture_output=True, text=True, timeout=10)

    def test_repeated_setup_and_unsupported_version(self):
        for _ in range(2):
            result = self.run_setup()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('[TAMAM]', result.stdout)
        self.stub(self.root / 'bin/scrcpy', "echo 'scrcpy 3.1'")
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.stub(self.root / 'bin/scrcpy', "echo 'scrcpy 1.25'")
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('[TAMAM]', result.stdout)
        self.assertIn('scrcpy 2.1', result.stderr)

    def test_missing_model_and_broken_venv_fail(self):
        (self.root / 'models/yolov8n.pt').unlink()
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('[TAMAM]', result.stdout)
        self.assertIn('Model bulunamadi', result.stderr)
        (self.root / 'venv/bin/python').unlink()
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('venv eksik', result.stderr)


if __name__ == '__main__':
    unittest.main()
