"""Legacy module path for old verification scripts and the team runner."""
import sys
from .. import LBH as _implementation

sys.modules[__name__] = _implementation
