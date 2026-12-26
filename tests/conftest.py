"""Shared by all the tests.

The tests name the files they need as the README does: ``checkpoints/hover_latest.zip``,
``assets/quadcopter.obj``. Those are paths from the project's folder, so that is where the
tests are run from, wherever pytest itself was started. (Started from another folder, the
tests that need a saved network used to find none and skip, without a word.)
"""

import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)
