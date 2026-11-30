"""MIE - Multi-LLM Intelligence Engine. Standard library only."""
import sys

__version__ = "0.6.0"   # bump on user-visible changes; smoke/evaluate print it so pasted output shows which code ran

if sys.version_info < (3, 10):
    raise SystemExit("MIE needs Python 3.10 or newer (this is %d.%d). Try: python3.10 -m mie" % sys.version_info[:2])
