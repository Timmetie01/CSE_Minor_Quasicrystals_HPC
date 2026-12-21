"""Expose the parent LBH implementation at the legacy lbh.engine import path.

The alias keeps existing team scripts, the analysis module and test patches
pointing at the same module object. Edit the search logic in LBH.py.
"""
import sys
from .. import LBH as _implementation

sys.modules[__name__] = _implementation
