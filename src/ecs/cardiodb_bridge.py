"""The half of ``ecs.store`` that runs inside cardiodb's own environment.

``ecs.store`` starts this file with cardiodb's interpreter (``uv run --project
<cardiodb> --no-sync python -I``), writes one JSON request to its stdin and reads
the answer from its stdout.  It imports ``cardiodb`` and nothing of this
repository: cardiodb is private and pins numpy 2, this repository is public and
pins numpy 1 for torch 2.2.2, so the two never share an interpreter.

Requests:

- ``{"op": "table", "name": ..., "corpus": ...}``: ``Store().read``, as Parquet.
- ``{"op": "query", "sql": ..., "layers": [...]}``: ``connect(Store(), layers)``,
  the result as Parquet.
- ``{"op": "tracings", "ids": [...], "samples": "harmonised" | "published"}``: for
  each id in order, a header of three little-endian int64 (samples, non-finite
  samples, clipped samples) and then the ``(samples, 12)`` array
  ``cardiodb.loader.load_many`` reads at 500 Hz in the canonical lead order.
  ``harmonised`` (the default) sends the store's 500 Hz array as little-endian
  int32 microvolts.  ``published`` sends a float publisher's own samples from
  cardiodb's native layer (cardiodb#148) as little-endian float32 millivolts,
  which holds SPH's float16 exactly; cardiodb refuses a record its native layer
  does not hold as published, and the refusal ends the answer.  An id the store
  does not hold at 500 Hz gets the header ``(NOT_HELD, 0, 0)`` and no samples,
  and the answer goes on, as the publisher's reader went on past a file it
  could not open.
"""

from __future__ import annotations

import io
import json
import struct
import sys
from typing import Any

MICROVOLTS_PER_MILLIVOLT = 1000
RATE_HZ = 500
WIRE = {"harmonised": "<i4", "published": "<f4"}  # µV past ±32,767 / mV as float32
UNITS = "mV"  # what load_many states, lead by lead, for both
CHUNK = 5000  # ids registered per waveform-index query
NOT_HELD = -1  # the sample count written for an id the store does not hold


def _parquet(frame: Any) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _tracings(ids: list[str], samples: str, out: Any) -> None:
    import numpy as np
    import pandas as pd
    from cardiodb.ingest import CANONICAL_LEADS
    from cardiodb.loader import load_many
    from cardiodb.store import Store, connect

    store = Store()
    connection = connect(store)
    for begin in range(0, len(ids), CHUNK):
        chunk = ids[begin : begin + CHUNK]
        connection.register("wanted", pd.DataFrame({"record_id": chunk}))
        counts = {
            record_id: (int(nonfinite), int(clipped))
            for record_id, nonfinite, clipped in connection.execute(
                "SELECT record_id, n_nonfinite, n_clipped FROM waveform"
                f" JOIN wanted USING (record_id) WHERE rate_hz = {RATE_HZ}"
            ).fetchall()
        }
        connection.unregister("wanted")
        held = iter(
            load_many(
                [i for i in chunk if i in counts],
                RATE_HZ,
                list(CANONICAL_LEADS),
                store,
                samples=samples,
            )
        )
        for record_id in chunk:
            if record_id not in counts:
                out.write(struct.pack("<qqq", NOT_HELD, 0, 0))
                continue
            tracing = next(held)
            if tracing.record_id != record_id or tracing.held_rate_hz != RATE_HZ:
                raise LookupError(f"{record_id}: the loader answered {tracing.record_id}")
            if set(tracing.units) != {UNITS}:
                raise ValueError(f"{record_id}: the loader answered {tracing.units}, not {UNITS}")
            if samples == "published":
                if tracing.signal.dtype.kind != "f":
                    raise TypeError(f"{record_id}: published as {tracing.signal.dtype}")
                # float16 and float32 widen to float32 exactly; float64 would not.
                if np.dtype(tracing.signal.dtype).itemsize > np.dtype(WIRE[samples]).itemsize:
                    raise TypeError(f"{record_id}: {tracing.signal.dtype} does not fit float32")
                wire = tracing.signal.astype(WIRE[samples])
                nonfinite, clipped = int(np.count_nonzero(~np.isfinite(wire))), 0
            else:
                wire = np.rint(tracing.signal * MICROVOLTS_PER_MILLIVOLT).astype(WIRE[samples])
                nonfinite, clipped = counts[record_id]
            out.write(struct.pack("<qqq", wire.shape[0], nonfinite, clipped))
            out.write(np.ascontiguousarray(wire).tobytes())


def main() -> None:
    request = json.loads(sys.stdin.read())
    out = sys.stdout.buffer
    op = request["op"]
    if op == "table":
        from cardiodb.store import Store

        out.write(_parquet(Store().read(request["name"], request.get("corpus"))))
    elif op == "query":
        from cardiodb.store import Store, connect

        connection = connect(Store(), request.get("layers", []))
        out.write(_parquet(connection.execute(request["sql"]).fetch_df()))
    elif op == "tracings":
        samples = request.get("samples", "harmonised")
        if samples not in WIRE:
            raise ValueError(f"no samples {samples!r}")
        _tracings(list(request["ids"]), samples, out)
    else:
        raise ValueError(f"no op {op!r}")
    out.flush()


if __name__ == "__main__":
    main()
