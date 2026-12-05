"""Add every subfolder of src/ to the import path, so scripts can keep the flat style "from cv import ...".

The folders only group files by purpose (see Section 3 (Layout) of README.md); all module names are unique,
so no import needs to change. Each script first adds src/ to sys.path and then imports this module;
scripts and tests are run from the repository root, so the relative paths data/, results/, figures/ are unaffected.
"""
import os
import sys

_SRC = os.path.dirname(os.path.abspath(__file__))
for _root, _dirs, _ in os.walk(_SRC):
    _dirs[:] = sorted(d for d in _dirs if d != "__pycache__")
    if _root not in sys.path:
        sys.path.insert(0, _root)      # insert(0): our own modules take priority over same-named packages in site-packages
