import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
LAUNCH = """
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from app.single_instance import claim_launch

claimed = claim_launch(sys.argv[2])
print('primary' if claimed else 'existing', flush=True)
if claimed and len(sys.argv) == 4:
    Path(sys.argv[3]).touch()
    sys.stdin.read(1)
"""


@unittest.skipUnless(os.name == "nt", "The packaged launcher is Windows-only")
class SingleInstanceTests(unittest.TestCase):
    def test_no_enumerable_windows_still_uses_the_mutex(self):
        from app import single_instance as guard

        error = guard.win32gui.error(guard.winerror.ERROR_FILE_NOT_FOUND, "EnumWindows", "no desktop")
        with patch.object(guard.win32gui, "EnumWindows", side_effect=error):
            self.assertIsNone(guard._find_running_window("test.exe"))
        denied = guard.win32gui.error(guard.winerror.ERROR_ACCESS_DENIED, "EnumWindows", "denied")
        with patch.object(guard.win32gui, "EnumWindows", side_effect=denied):
            with self.assertRaises(guard.win32gui.error):
                guard._find_running_window("test.exe")

    def test_second_process_exits_and_launch_is_available_after_owner_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ready = root / "ready"
            command = [
                sys.executable, "-B", "-c", LAUNCH, str(ROOT), str(root / "VideoCaptioner.exe")
            ]
            primary = subprocess.Popen(
                [*command, str(ready)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                deadline = monotonic() + 5
                while not ready.exists() and primary.poll() is None and monotonic() < deadline:
                    sleep(0.02)
                self.assertTrue(ready.exists(), "First process did not claim the launcher")
                duplicate = subprocess.run(command, capture_output=True, text=True, check=True, timeout=7)
                self.assertEqual(duplicate.stdout.strip(), "existing")
            finally:
                try:
                    output, error = primary.communicate(input="q", timeout=5)
                except subprocess.TimeoutExpired:
                    primary.kill()
                    primary.communicate()
                    raise
            self.assertEqual(primary.returncode, 0, error)
            self.assertEqual(output.strip(), "primary")
            relaunched = subprocess.run(command, capture_output=True, text=True, check=True, timeout=7)
            self.assertEqual(relaunched.stdout.strip(), "primary")

