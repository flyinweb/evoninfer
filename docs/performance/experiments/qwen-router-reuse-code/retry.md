# Retry after the route parity rejection

Attempt 20261217T105420Z-4e45362f failed the planned routing fingerprint
gate on seed 104. Seed 209 also recorded 10,905 logical hits versus 10,901
with the table. Marking the backing argsort as a graph output can invalidate
the Metal top-k fusion, which declares only selected IDs and weights as
outputs. Retain a separate final view of the selected IDs instead. Use the
same reader configuration, cohorts, controls, metrics and rejection rules
from the frozen plans. Run tools only after code passes route parity.

The leaf view reproduced both mismatches. That rules out marking the
backing storage as the sole explanation. Instead materialize only the
selected I32 view with a Metal duplicate operation, replacing each table
upload and gather with a copy of eight IDs. Keep the same two controls,
graded inputs, counters, route fingerprints and decision thresholds for
both code and tools. Stop on a route mismatch before running tools.
