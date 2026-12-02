"""The append-only belief record (K-record) for one KT neuron.

Rules, carried over from the toy without change:

- k (knowledge time) advances ONLY on an epistemic event, which is an
  open_belief. Closing an interval does not advance k.
- Belief intervals are [k_start, k_end). Closing is the only mutation:
  a closed interval is never rewritten, never reopened. The successor
  opens at the same k its predecessor closed at (contiguity).
- Each row is sealed in a SHA-256 prev-hash chain. k_end cannot sit
  in the row's birth hash (closing is the one allowed mutation), so
  closing seals it separately: close_belief stamps a close_seal,
  SHA-256 over the row hash, k_end, kid and seq, and verify()
  recomputes it for every closed row. A forged k_end, a missing
  seal, or a seal on an open row all fail verification.
- verify() also accepts an external anchor (see anchor()): a head
  hash and row count held outside the record. Against an anchor,
  truncating rows or rewriting and re-hashing the whole chain fails,
  even though the rewritten chain is internally consistent.
- Authority lives on the 0.1 grid: 11 levels, 0.0 .. 1.0.
- Authority gate: the seat belongs to the strongest standing claim. A
  strictly weaker claim records as a candidate only and the standing
  value does not move. An equal claim from the same source reaffirms.
  An equal-or-stronger claim from a different source re-seats (a peer
  challenge is how a lie gets in -- and how the truth gets back).
"""

import hashlib
import json


def q(a: float, g: float = 0.1) -> float:
    """Quantize authority to the grid of step g (default 0.1).

    g must divide 1.0 (0.1, 0.01, 0.001, ...). The grid is the
    record's granularity: finer grids hold more distinct values.
    """
    n = round(1.0 / g)
    return round(min(1.0, max(0.0, a)) * n) / n


def q10(a: float) -> float:
    """Authority lives on the 0.1 grid: 11 levels, 0.0 .. 1.0."""
    return q(a, 0.1)


class KRecord:
    """Append-only belief record. Closing an interval is the only mutation."""

    def __init__(self, kid: str, grid: float = 0.1):
        if not kid:
            raise ValueError("no KID, no record: a KID is required at birth")
        if grid <= 0 or grid > 1 or abs(1.0 / grid - round(1.0 / grid)) > 1e-9:
            raise ValueError("grid must divide 1.0 (0.1, 0.01, 0.001, ...)")
        self.kid = kid
        self.grid = grid
        self.k = 0            # knowledge time: advances ONLY on epistemic events
        self.rows = []        # sealed + open belief rows
        self.seq = 0

    def _hash(self, row: dict) -> str:
        body = {f: row[f] for f in
                ("seq", "kid", "field", "value", "authority", "source", "k_start", "prev_hash")}
        blob = json.dumps(body, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def _close_seal(self, row: dict) -> str:
        """Seal a row's closing: binds k_end to the row's birth hash."""
        body = {"hash": row["hash"], "k_end": row["k_end"],
                "kid": row["kid"], "seq": row["seq"]}
        blob = json.dumps(body, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def open_belief(self, field, value, authority, source):
        row = {"seq": self.seq, "kid": self.kid, "field": field, "value": value,
               "authority": q(authority, self.grid), "source": source,
               "k_start": self.k, "k_end": None,
               "prev_hash": self.rows[-1]["hash"] if self.rows else "GENESIS"}
        row["hash"] = self._hash(row)
        self.rows.append(row)
        self.seq += 1
        self.k += 1           # an epistemic event: k advances
        return row

    def close_belief(self, row):
        assert row["k_end"] is None, "already closed -- history does not reopen"
        row["k_end"] = self.k   # the interval ends AT this k; the successor
                                # opens at the same k (contiguity), and the
                                # open is the event that advances k.
        row["close_seal"] = self._close_seal(row)

    def standing(self, field):
        """The currently-open belief for a field, or None."""
        for row in reversed(self.rows):
            if row["field"] == field and row["k_end"] is None:
                return row
        return None

    def replace(self, field, value, authority, source, authority_dock=0.0):
        """Seat a new belief for a field under the authority gate.

        Returns (status, row): "candidate" (standing unchanged),
        "reaffirmed" (standing unchanged), or "seated" (new open row).
        A dock subtracts from whatever authority a re-seated belief may
        carry: restoration is never free.
        """
        cur = self.standing(field)
        if cur is not None and q(authority, self.grid) < cur["authority"]:
            return ("candidate", cur)
        if cur is not None and q(authority, self.grid) == cur["authority"] and source == cur["source"]:
            return ("reaffirmed", cur)
        if cur is not None:
            self.close_belief(cur)
        seated = q(authority - authority_dock, self.grid)
        return ("seated", self.open_belief(field, value, seated, source))

    def anchor(self):
        """External anchor for this record: head hash + row count + kid.

        Hold this OUTSIDE the record (a manifest, a second store, a
        printed receipt). verify(anchor=...) then detects what the
        chain alone cannot: deleted tail rows and full-chain rewrites
        that re-hash consistently.
        """
        return {"head_hash": self.rows[-1]["hash"] if self.rows else "GENESIS",
                "row_count": len(self.rows),
                "kid": self.kid}

    def verify(self, grid: float = None, anchor: dict = None):
        """Walk the chain: hashes, linkage, grid, interval contiguity.

        Checks the record's own grid by default (0.1 for v1 records);
        pass a grid to check a record against a different one. Pass an
        anchor from anchor() to also pin the head hash and row count.
        """
        g = self.grid if grid is None else grid
        n = round(1.0 / g)
        prev = "GENESIS"
        last_close = {}
        for row in self.rows:
            if row["hash"] != self._hash(row):
                return f"FAIL: row seq={row['seq']} field={row['field']} -- hash mismatch (forged or altered)"
            if row["prev_hash"] != prev:
                return f"FAIL: row seq={row['seq']} -- chain link broken"
            if abs(row["authority"] * n - round(row["authority"] * n)) > 1e-9:
                return f"FAIL: row seq={row['seq']} -- authority off the {g} grid"
            f = row["field"]
            if f in last_close and row["k_start"] != last_close[f]:
                return f"FAIL: row seq={row['seq']} field={f} -- interval gap (opened at k={row['k_start']}, predecessor closed at k={last_close[f]})"
            if row["k_end"] is not None:
                if row["k_end"] <= row["k_start"]:
                    return f"FAIL: row seq={row['seq']} -- empty interval"
                seal = row.get("close_seal")
                if not seal:
                    return f"FAIL: row seq={row['seq']} field={f} -- closed row missing its close seal"
                if seal != self._close_seal(row):
                    return f"FAIL: row seq={row['seq']} field={f} -- close seal mismatch (k_end forged or altered)"
                last_close[f] = row["k_end"]
            elif row.get("close_seal"):
                return f"FAIL: row seq={row['seq']} field={f} -- open row carries a close seal (history reopened)"
            prev = row["hash"]
        if anchor is not None:
            if anchor.get("kid") != self.kid:
                return f"FAIL: anchor kid {anchor.get('kid')!r} does not match record kid {self.kid!r}"
            if anchor.get("row_count") != len(self.rows):
                return f"FAIL: row count {len(self.rows)} differs from anchor {anchor.get('row_count')} (rows added or deleted)"
            if anchor.get("head_hash") != prev:
                return "FAIL: head hash differs from anchor (chain rewritten or tail altered)"
        return f"OK: {len(self.rows)} rows, chain sealed, intervals contiguous, k now {self.k}"
