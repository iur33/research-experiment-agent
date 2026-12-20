import subprocess
import sys
from pathlib import Path

from scripts.verify_results import verify


def test_summary():
    verify()


def test_offline_examples():
    root = Path(__file__).resolve().parents[1]
    for args, value in [
        ("163 stack code", "3.0692"),
        ("163 stack both", "8.46662"),
        ("151 tone both --first", "7.53404"),
    ]:
        output = subprocess.check_output(
            [sys.executable, "-m", "eval.openlab.replay", *args.split()], cwd=root, text=True
        )
        assert output.strip().endswith(value)
