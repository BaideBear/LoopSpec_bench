# xjw_group expiration and per-group evidence publication

The user supplied the expiration deadline **2026-12-06 14:35:04 Asia/Shanghai**
(`2026-12-06T06:35:04Z`). The panel keeps its original frozen 64 executions,
GPU7, source `88d3015e9bb858174444a5c767659dae48c266ec`, inputs and timings.
The archival workers perform CPU and network work outside the timed runner.

Each newly sealed `slot-*/complete.json.gz` triggers archival; this does not
wait for all groups in a batch tier. The current panel contains 64 groups
across seven tiers and 12 arms/group. The archival registry is
`configs/forest_expiry_archive_20261206.json`. Add each future experiment root
to the registry and start its archival worker before accepting its results.

1. The cluster worker `scripts/archive_forest_groups.py` checks the sealed
   group and input binding, bundles the launch, frozen candidate plan, closure
   manifest, binding, all arm receipts, output tokens, and raw attempt signals.
   It never restarts, modifies, or imports the GPU runner.
2. It uploads the compact archive directly from the cluster to persistent
   storage, reads it back, and checks SHA-256 before recording a successful
   receipt. A failed readback remains an error and is retried.
3. `scripts/publish_forest_groups.py` retrieves only these small evidence
   archives. A dedicated local Git checkout validates archive/member hashes
   and identities, then makes nonforce commits to `main`. Each newly observed
   group receives its own commit. Concurrent upstream commits are preserved
   by fetching the current main and replaying the immutable evidence files.
4. Publication is acknowledged only after a successful push and a fetch that
   confirms the commit is reachable on remote `main`. Commit acknowledgements
   are retained in the publisher journal and copied back to the cluster.

The repository evidence lives under the experiment's `group-archives/`
directory. Each JSON receipt names its exact archive, SHA-256, byte size,
identity and verified persistent-storage copy. Archive manifests hash every
member. Failures are retained as failures, never converted to a zero speedup.
This is transport/integrity validation; scientific validation continues to
use the study's `audit_progress.py`.

The cluster watcher and Git publisher poll every 15 seconds. Transport and
GitHub outages can delay publication; they are recorded rather than treated
as successful archival. The cluster watcher is independent of the laptop
and protects results in persistent storage if the local publisher loses
connectivity. GitHub publication uses the existing local SSH credentials,
so the publisher machine must remain awake and connected. No credentials,
models or environments are copied into the repository or through the laptop.

The original controller's completed-tier and terminal archives remain in
place in addition to this per-group protection. Five CPU regression tests
cover idempotence, failed readback/retry, mismatched/unsealed bindings,
corrupt/unsafe copied archives and changed local evidence. These tests do
not claim the inference experiment is complete.

## December 6 source-to-online inventory

At 05:30–05:32 Asia/Shanghai, the four registered A800 runs were terminal
and their recorded controller PIDs were absent. All 126 catalogued archive
packets were freshly checked against the source archive bytes, member
manifests, local receipts, and Git objects on fetched online `main`.
The detailed inventory is
[expiry-group-readiness-20261206.json](expiry-group-readiness-20261206.json).

These packets include 122 fixed-batch measurement groups (64 protected
groups and 58 coda-control groups), one untimed target diagnostic, one
failure bundle, one external native qualification, and one native-load
probe. They are not 126 successful timed inference batches. The coda B64
failure remains a failure; this inventory neither restarts it nor fills in
its missing speed points.

This check reused the recorded persistent-storage readback receipts and
freshly compared source and online Git bytes. It did not perform a new
persistent-storage GET, transfer a model/environment, or start a GPU job.
It covers the registered packets, rather than an exhaustive inventory of
every file on the expiring instance. Current H800 main experiments and
their independent n32 backups are outside this A800 inventory.
