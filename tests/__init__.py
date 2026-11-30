import os
import tempfile

# The CLI tools record usage in MIE_DB (default ./mie.db). Tests must never create that file in the repository.
os.environ.setdefault("MIE_DB", os.path.join(tempfile.gettempdir(), "mie-tests-unused.db"))
