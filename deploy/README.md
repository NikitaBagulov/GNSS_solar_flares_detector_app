# Deployment

The deploy runner is a system service, so production services must also be
system units. Install them once on the server as root:

```bash
sudo install -m 0644 deploy/systemd/gnss-results.system.service /etc/systemd/system/gnss-results.service
sudo install -m 0644 deploy/systemd/gnss-worker.system.service /etc/systemd/system/gnss-worker.service
sudo systemctl daemon-reload
sudo systemctl enable --now gnss-results.service gnss-worker.service
sudo loginctl enable-linger user
```

Verify the boot configuration and current processes:

```bash
loginctl show-user user -p Linger
systemctl is-enabled gnss-results.service gnss-worker.service
systemctl is-active gnss-results.service gnss-worker.service
systemctl --no-pager status gnss-results.service gnss-worker.service
```

The production units are system services. For the per-user systemd manager,
use these diagnostics when investigating runner or user-session units:

```bash
systemctl --user status
journalctl --user -n 100 --no-pager
journalctl --user -f
```

To verify that deployment restarts both production services, record their PIDs,
run the deployment, and check that both PIDs changed and both health checks
pass:

```bash
systemctl show -p MainPID --value gnss-results.service gnss-worker.service
./deploy/deploy.sh "$(git rev-parse HEAD)"
systemctl is-active gnss-results.service gnss-worker.service
curl --fail http://127.0.0.1:8001/
systemctl show -p MainPID --value gnss-results.service gnss-worker.service
```

The deployment runner must be able to reload and restart these units. If the
runner is not installed as root, add a narrowly scoped sudoers rule once:

```text
user ALL=(root) NOPASSWD: /usr/bin/systemctl daemon-reload, /usr/bin/systemctl restart gnss-results.service, /usr/bin/systemctl restart gnss-worker.service, /usr/bin/systemctl is-active gnss-results.service, /usr/bin/systemctl is-active gnss-worker.service
```

Save it as `/etc/sudoers.d/gnss-deploy` and validate it with:

```bash
sudo visudo -cf /etc/sudoers.d/gnss-deploy
```

The service units run as `user` and use the fixed production path. Run the
self-hosted runner systemd service as the same `user` (set `User=user` in its
unit). It must have labels `self-hosted`, `linux`, and `x64`; systemd will
restart it if it exits. The deployment script performs the fetch and checkout;
the workflow must not checkout the target commit first, or deployment rollback
will no longer know which commit to restore.

Install a GitHub Actions self-hosted runner on the server and add the labels
`self-hosted`, `linux`, and `x64`. The deploy workflow runs locally on that
machine, so no SSH secrets are required and the private address is reachable.

The deploy workflow uses the fixed server path
`/home/user/app/GNSS_solar_flares_detector_app`.

If `git fetch` fails with `insufficient permission for adding an object to
repository database .git/objects`, inspect the effective runner user and Git
ownership **on the server**:

```bash
id -un
stat -c '%U:%G %A %n' /home/user/app/GNSS_solar_flares_detector_app/.git /home/user/app/GNSS_solar_flares_detector_app/.git/objects
find /home/user/app/GNSS_solar_flares_detector_app/.git/objects -type d ! -writable -print
```

The top-level `.git/objects` can be writable while nested hash or `pack`
directories are not. With the runner stopped, if `.git` contains files created
by root or a different account, restore ownership of Git metadata (including
existing objects) once:

```bash
sudo chown -R user:user /home/user/app/GNSS_solar_flares_detector_app/.git
```

If the affected directories are owned by `user` but lack write permission,
inspect their modes and ACLs before repairing those directories. If all
directories are writable, also check free space and inodes with `df -h` and
`df -i` on the repository filesystem.

Ensure the runner systemd unit runs as `user`, restart that unit, and rerun the
failed deployment job. Do not run deployment Git commands with `sudo`: doing so
will create root-owned objects again. Keep `data/` and `results/` ownership
appropriate for the production services; the repair above touches only `.git`.

The deployment script updates tracked files only and preserves `data/`, `results/`
and server-side untracked artifacts. It records the previous `main` commit and
automatically restores it, restarts both services, and reruns the health check
if deployment fails. It never runs `git clean`.

## Queue worker

The worker service uses `main.py --mode queue`. Discovery creates durable SQLite
jobs in `data/pipeline_queue.sqlite3`; jobs then move through download,
preprocessing, index, and plotting stages. Jobs are deduplicated by date or
`flare_key`, claimed transactionally, retried up to three times, and stale
running jobs are reclaimed after two hours. Terminal errors remain in SQLite
for inspection:

```bash
sqlite3 data/pipeline_queue.sqlite3 \
  'select id, job_type, flare_key, status, attempts, last_error from jobs order by id desc limit 20;'
sudo journalctl -u gnss-worker.service -f
```

The existing `once` and `service` modes remain available for controlled manual
runs. Queue workers should be kept to one process initially because the legacy
JSON state and plotting libraries are not fully process-independent.

## Additional dTEC derivative indices (automatic catalog backfill)

After deploying this version, the existing `gnss-worker.service` starts an
independent background worker in queue mode. No new systemd unit or CLI flags
are required. It scans **all classes and dates** under `results/` immediately
and every 30 minutes, including legacy flat event directories. Existing maps
for `dtec_2_10`, `dtec_10_20`, and `dtec_20_60` are queued separately.
ROTI is never queued or calculated by this additional worker.

The derivative worker does not change the existing download/preprocessing/index
queue, `state.json`, ordinary index CSVs, or original maps. Its durable queue is
`data/derivative_indices.sqlite3` (under `--data_download_path` if overridden).
Processing is serial within this additional worker, with at most three attempts
per source revision. A file lock prevents duplicate derivative workers.
After a restart unfinished work is recovered; valid completed products are
skipped. Changed source size/mtime queues a new revision, and missing/corrupt
outputs of successful jobs are repaired on the next scan.

Outputs live alongside ordinary `indices/`, in:

```text
results/<class>/<event>/indices_derivative/
  indices_derivative_dtec_2_10.csv
  indices_derivative_dtec_2_10.json
  indices_derivative_dtec_10_20.csv
  indices_derivative_dtec_10_20.json
  indices_derivative_dtec_20_60.csv
  indices_derivative_dtec_20_60.json
```

CSV columns: `time`, `n_cells`, `day_night_index`, `gsflai_index`, `isfai_index`.
All three index values are in **TECu/min**. JSON records method/version,
source fingerprint and row count. Files are published through temporary files;
the worker holds only three gridded epochs in memory.

Method matches the pilot: mean dTEC in fixed 2° × 2° cells, signed central
difference at a 30-second cadence, equal weight per valid cell at cell centers.
Require finite values in all three epochs; do not interpolate or bridge gaps.
First/last epochs have no derivative. This is an Eulerian **field** derivative,
not a GNSS-track derivative; changing observations within cells can contribute
artifacts. It does not replace the original point-based approach.

Only available maps are processed. Missing maps are not downloaded by this
backfill; maps arriving later are picked up on the next scan. Failed jobs
remain visible in SQLite rather than silently counting as completed.

```bash
sudo journalctl -u gnss-worker.service -f
sqlite3 data/derivative_indices.sqlite3 \
  'select status, count(*) from jobs group by status;'
sqlite3 data/derivative_indices.sqlite3 \
  'select id, flare_key, attempts, last_error from jobs where status in ("failed","dead");'
```
