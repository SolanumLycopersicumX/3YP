from __future__ import annotations

import os
import subprocess
import sys


def test_physionet_loader_imports_without_preconfigured_numba_cache_dir():
    env = os.environ.copy()
    env.pop("NUMBA_CACHE_DIR", None)
    env["PYTHONPATH"] = "02_Code/EEG_Classification"

    result = subprocess.run(
        [sys.executable, "-c", "import physionet_loader; print('ok')"],
        cwd=os.getcwd(),
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
