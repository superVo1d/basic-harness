"""Test package.

The production ``.env`` may carry a real ``DATABASE_URL`` and ``API_TOKEN``.
The unit suite runs in file mode without bearer auth, so clear both before any
settings are read.
"""

import os

os.environ["DATABASE_URL"] = ""
os.environ["API_TOKEN"] = ""
