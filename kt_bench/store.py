"""Record store and snapshot store for the bench.

The record store is the bench-level registry over the per-row K-records
that live on the KTLinear layers: it maps (layer name, row) to
(KID, KRecord) and can verify every chain at once -- including that
each live row still hashes to the value its standing record holds, so
a live weight changed with no record write cannot pass silently.

The snapshot store holds the plan's §5 discipline: at each
consolidation a snapshot stores the full tensor state (an ordinary
checkpoint, deep-copied), keyed by bench k, while the records store
per-KID value-hashes of that snapshot. Any past belief re-materializes
exactly: snapshot + interval lookup. Snapshots are derived data -- the
ledger is the truth; snapshots are readings of it.

Both stores are cold beside the tensors. Nothing here runs on the
forward path.
"""

import numpy as np


class RecordStore:
    """Registry over every KT row's K-record in the model."""

    def __init__(self):
        self.entries = []  # (layer_name, row, kid, KRecord)
        self.layers = {}   # layer_name -> KTLinear (for live checks)
        self.anchors = {}  # (layer_name, row) -> anchor dict, taken at
                           # consolidation boundaries and held here,
                           # outside the records they pin

    def register_layer(self, layer_name, kt_linear):
        self.layers[layer_name] = kt_linear
        for i, (kid, rec) in enumerate(zip(kt_linear.kids, kt_linear.records)):
            self.entries.append((layer_name, i, kid, rec))

    def record_ks(self):
        """Current k per record, in registration order."""
        return [rec.k for *_key, rec in self.entries]

    def row_counts(self):
        """Sealed + open rows per record, in registration order."""
        return [len(rec.rows) for *_key, rec in self.entries]

    def take_anchors(self):
        """Pin every record's current state in the store's anchor book.

        Called at consolidation boundaries. verify_all then checks
        each chain against its stored anchor, so a rewrite that
        re-hashes consistently -- including one that rewrites the
        standing row's value to match a tampered live weight -- fails
        against the state pinned here instead of passing on internal
        consistency alone.
        """
        for layer_name, row, _kid, rec in self.entries:
            self.anchors[(layer_name, row)] = rec.anchor()

    def verify_all(self):
        """Verify every chain AND that live rows match their records.

        Returns a list of (layer, row, result). A row passes only if
        its chain verifies and its live tensor hash equals the hash
        held in its standing "row" belief -- so a live weight changed
        with no record write fails here instead of passing silently.

        Semantics, stated plainly: this certifies live == sealed.
        Between consolidations the fast trace legitimately drifts, and
        after a flip the live tensors deliberately run an older sealed
        interval; both report as live mismatches until the next
        consolidation re-seats. Call it at consolidation boundaries
        for a clean bill, or read the mismatch as "unsealed drift".
        """
        out = []
        for layer_name, row, _kid, rec in self.entries:
            result = rec.verify(anchor=self.anchors.get((layer_name, row)))
            if result.startswith("OK"):
                standing = rec.standing("row")
                live = self.layers[layer_name].row_hashes()[row]
                if standing is None or standing["value"] != live:
                    result = (f"FAIL: layer {layer_name} row {row} -- live row "
                              f"hash differs from standing record "
                              f"(live weight changed with no record write)")
            out.append((layer_name, row, result))
        return out

    def all_ok(self):
        return all(result.startswith("OK") for *_key, result in self.verify_all())


class SnapshotStore:
    """Full tensor checkpoints keyed by bench k."""

    def __init__(self):
        self.snapshots = {}  # bench_k -> {layer_name: (W copy, b copy)}

    def take(self, bench_k, layers):
        """Deep-copy every layer's tensors under bench_k."""
        self.snapshots[bench_k] = {
            name: (layer.W.copy(), layer.b.copy()) for name, layer in layers
        }

    def restore(self, bench_k, layers):
        """Copy a snapshot back into the layers, exactly.

        Raises KeyError for an unknown bench k. Restoration is exact
        because snapshots are copies, not recomputations.
        """
        snap = self.snapshots[bench_k]  # KeyError if never taken
        for name, layer in layers:
            w, b = snap[name]
            layer.W[:] = w
            layer.b[:] = b

    def available(self):
        return sorted(self.snapshots)
