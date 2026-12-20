"""Exercise the opt-in grounding policy through the guarded IQ1 worker."""

import sys
from pathlib import Path
from unittest.mock import patch

import screen_mixed_tools as mixed
import screen_tool_policy as policy

from evoninfer.tool_grounding import grounded_request

if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        with patch.object(policy, "guide", grounded_request):
            raise SystemExit(policy.worker())
    with patch.object(mixed, "__file__", __file__):
        mixed.main(sys.argv[1], Path(sys.argv[2]))
