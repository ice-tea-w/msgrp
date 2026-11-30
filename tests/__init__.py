"""MSGRP 框架的测试套件。

该包无需安装即可导入：本模块把 ``src`` 加入 ``sys.path``。运行全部测试::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
