# training-monitor-client

Python client for the SPICE training monitor. It registers a run, streams
metrics, and uploads media, artifacts and dataset manifests, from a training
script, a notebook, or a kernel that cannot be read until it finishes.

The client never blocks a training step on the network. Points go into an
in-memory queue, are appended to a local JSONL spool, and a background thread
posts them every few seconds. A dropped connection, a restarted server, or a
process that dies mid-run leaves the points on disk; the next flush or the
next run with the same key sends them.

## Install

```bash
pip install -e .
```

A PyPI release is planned; the package name is `training-monitor-client`.

## Quick start

```python
import training_monitor_client as tm

with tm.init(
    server="https://monitor.example",
    token="spice_...",
    project="a6a41a3fb0664037a49eb6cf0395bf9f",
    run="1hyq",
    config={"lr": 3e-4, "episodes": 40},
    tags=["baseline"],
) as run:
    for episode in range(40):
        run.log(step=episode, b_q_mean=..., n_survivors=...)
    run.log_structure("outputs/1hyq.pdb")
```

Leaving the block closes the run: without an exception it finishes as `finished`, and with one it posts `failed` before the exception propagates. Callers that do not use `with` should call `run.finish()` themselves.

`server` and `token` fall back to `SPICE_MONITOR_URL` and
`SPICE_MONITOR_TOKEN`, and `project` and `run` to `SPICE_PROJECT` and
`SPICE_RUN`. A kernel keeps its credentials in the host environment and
names only what it is training.

`init` also records provenance into the run config: the git commit, branch
and dirty flag of the working directory, the host, platform and Python
version, the launch command with secret-looking flags redacted, and torch's
version, CUDA build and GPU names when torch is installed. Pass
`capture_provenance=False`, or put your own `provenance` object in `config`,
to turn the automatic capture off.

## Async

```python
import training_monitor_client as tm

run = await tm.init_async(project="posttrain", run="1hyq")
await run.log(step=episode, loss=loss)
await run.finish()
```

`init_async` returns an `AsyncRun` with the same methods, all awaitable. It
drains its queue on one asyncio task, and file reads for uploads run in
`asyncio.to_thread`. A synchronous `fit` callback should use `init`.

## What you can log

| Call | Effect |
|---|---|
| `run.log(step, metrics=None, **values)` | One metric point per finite number |
| `run.log_config(config, merge=True)` | Merge hyperparameters into the run |
| `run.summary(**values)` | Merge fields into the run summary |
| `run.log_image(key, path, step=0)` | Upload an image to the run page |
| `run.log_structure(path, key="structure")` | Upload PDB or mmCIF for the Mol* viewer |
| `run.log_model(path, key="model")` | Upload glTF/GLB, OBJ, STL or PLY for the mesh viewer |
| `run.log_artifact(name, path=None, uri="", kind="file", role="output")` | Register an input or output in the project registry |
| `run.log_dataset(name, path)` | Register a directory as a dataset version (hashes each file, uploads nothing) |
| `run.sync()` | Flush the queue now |
| `run.pending` | Points still waiting for the server |
| `run.finish(state="finished")` | Send the final summary, flush, stop; `True` when nothing is left to replay |

`tags=[...]` labels the run; the first tag groups its card on a comparison panel. Tags are registered with the run at `init`, and a re-registration that omits them does not clear them.

`log` and `summary` accept any metric names. The dashboard plots whatever
arrives; there is no schema to declare.

Media uploads are best effort and are not spooled: the file is already on
disk, so a failed upload loses one image and nothing else.

`log_dataset` stops at the server's 50,000-file manifest limit and raises a
`RuntimeWarning` when a directory is larger, because the version then
describes only the files it read.

## Modes

Set `SPICE_MONITOR_MODE` or pass `mode=`:

- `online` (default) posts everything. Needs a token.
- `offline` spools points and posts nothing. A later online run with the same
  `project` and `run` replays the spool.
- `disabled` makes every call a no-op. Use it in CI and on benchmark hosts
  where nothing should leave the machine.

The spool lives in `$XDG_CACHE_HOME/spice-monitor` (or `~/.cache/spice-monitor`)
and is capped at 100 MiB per run, newest points kept. Set
`SPICE_MONITOR_SPOOL` to move it, for example into a kernel's working
directory when the cache is wiped between sessions.

## Framework callbacks

```python
trainer = pl.Trainer(logger=tm.lightning_logger(run))
trainer = transformers.Trainer(..., callbacks=[tm.hf_callback(run)])
model.fit(..., callbacks=[tm.keras_callback(run)])
model.fit(..., callbacks=[tm.paddle_callback(run)])
```

Each callback imports its framework when called, so Lightning, Transformers,
Keras and Paddle stay optional. The Paddle callback writes the same
`train/<metric>` and `eval/<metric>` tags as Paddle's VisualDL callback. Hyperparameters, metrics and the end of training are
forwarded; strings and NaNs are dropped.

## Retry and failure

A request is retried on connection errors, 408, 425, 429, 500, 502, 503 and
504, with exponential backoff, jitter, and `Retry-After` honoured up to a
minute. A 4xx that will not improve with a repeat (400, 401, 403, 404, 409,
422) is returned to the caller as a failure and not repeated. The transport
returns a reply object instead of raising, so a monitor outage cannot raise
into a training loop.

Every point carries a client-assigned id. If a batch is retried after the
server stored it but its response was lost, the server skips the ids it
already has, so the step is not duplicated. Rows written by older clients
have no id and keep the old behaviour.

## Single-file build

A kernel that cannot install packages can copy `spice_track.py` from the
monitor repository. It is generated from these modules — the same wire
format, spool and retry policy, with a urllib transport instead of httpx — so
the two clients cannot drift:

```bash
uv run python tools/bundle.py ../training_monitor/spice_monitor/client/spice_track.py
uv run python tools/bundle.py --check ../training_monitor/spice_monitor/client/spice_track.py
```

`--check` exits non-zero when the checked-in file is stale.

## License

AGPL-3.0-or-later.
