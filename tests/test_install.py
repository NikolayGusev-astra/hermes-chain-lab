"""Exercise the installed plugin, never the source package on PYTHONPATH."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PROBE = """
import sys


def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
        raise RuntimeError('offline')


sys.addaudithook(offline)
# A fresh data root must not start a package manager or relaunch Python.
from hermes_cli import venv_sync
venv_sync.prepare_launch = lambda *args: None

from hermes_cli.config import load_config_readonly
from plugins.context_engine import configured_engine, load_context_engine
from agent.agent_init import _select_context_engine

cfg = load_config_readonly()
name = configured_engine(cfg)
assert name == 'chain_lab', name
assert 'chain_lab' not in (cfg.get('plugins', {}).get('enabled') or [])
assert load_context_engine(name).name == name
assert _select_context_engine(cfg).name == name
assert _select_context_engine({'context': {'engine': 'compressor'}}) is None
"""


class InstallTest(unittest.TestCase):
    def test_selected_without_general_plugin_enable(self):
        core = Path(importlib.util.find_spec('hermes_cli').origin).parent.parent
        source = Path(__file__).resolve().parents[1] / 'chain_lab'
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / '.hermes'
            shutil.copytree(source, home / 'plugins' / 'chain_lab')
            (home / 'config.yaml').write_text('context: {engine: chain_lab}\n', encoding='utf-8')
            result = subprocess.run(
                [sys.executable, '-B', '-c', PROBE], cwd=tmp, timeout=30,
                env={'HOME': tmp, 'HERMES_HOME': str(home), 'TMPDIR': tmp,
                     'PYTHONPATH': str(core), 'PATH': os.defpath,
                     'UV_OFFLINE': '1', 'PIP_NO_INDEX': '1'},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
