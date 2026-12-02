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
        self._last_seal = ""  # close seal of the most recent close

    def _hash(self, row: dict) -> str:
        fields = ["seq", "kid", "field", "value", "authority", "source", "k_start", "prev_hash"]
        if "prev_seal" in row:
            # Rows born after the seal-chaining fix bind the previous
            # close seal into their birth hash, so reopening or
            # re-sealing an earlier row breaks this row's hash.
            # Older rows lack the key and hash as they always did.
            fields.append("prev_seal")
        body = {f: row[f] for f in fields}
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
               "prev_hash": self.rows[-1]["hash"] if self.rows else "GENESIS",
               "prev_seal": self._last_seal}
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
        self._last_seal = row["close_seal"]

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

    def _birth_hash(self, rows) -> str:
        """Hash over the covered rows' birth identities (seq + hash)."""
        state = [[r["seq"], r["hash"]] for r in rows]
        blob = json.dumps(state, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def anchor(self):
        """External anchor for this record, held OUTSIDE the record
        (a manifest, a second store, a printed receipt).

        The anchor pins a PREFIX of the record:
        - birth_hash covers every covered row's seq and birth hash,
          so deletions and consistent rewrites inside the prefix fail;
        - closed pins k_end and the close seal of every row that was
          CLOSED when the anchor was taken, so reopening or
          re-sealing one of them fails;
        - rows open at anchor time may close afterward (closing is
          the record's one legitimate mutation, and the seal chain
          binds it), and rows appended after the anchor are allowed.
        - standing pins the open row of every field (seq, authority,
          source), so verify(anchor) can name the fields whose
          standing belief changed after the anchor. An anchor
          certifies a prefix, never the future: rows past the
          covered prefix are reported as outside its coverage, not
          silently blessed.
        """
        return {"head_hash": self.rows[-1]["hash"] if self.rows else "GENESIS",
                "row_count": len(self.rows),
                "kid": self.kid,
                "birth_hash": self._birth_hash(self.rows),
                "closed": {str(r["seq"]): [r["k_end"], r.get("close_seal") or ""]
                           for r in self.rows if r["k_end"] is not None},
                "standing": {r["field"]: [r["seq"], r["authority"], r["source"]]
                             for r in self.rows if r["k_end"] is None}}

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
        open_fields = set()  # fields whose standing row has been seen
        # Seal chain, checked in knowledge-time order: a row's
        # prev_seal must be the seal of the last close that happened
        # before it opened -- the closed row with the largest
        # k_end <= this row's k_start (a close and its successor's
        # open share a k). Seq order is NOT close order: a row can
        # open before an earlier-seq row closes.
        closes = sorted((r["k_end"], r.get("close_seal") or "")
                        for r in self.rows if r["k_end"] is not None)
        for row in self.rows:
            if row["hash"] != self._hash(row):
                return f"FAIL: row seq={row['seq']} field={row['field']} -- hash mismatch (forged or altered)"
            if row["prev_hash"] != prev:
                return f"FAIL: row seq={row['seq']} -- chain link broken"
            if "prev_seal" in row:
                expected = ""
                for k_end, seal in closes:
                    if k_end <= row["k_start"]:
                        expected = seal
                    else:
                        break
                if row["prev_seal"] != expected:
                    return f"FAIL: row seq={row['seq']} field={row['field']} -- prev_seal mismatch (an earlier close was reopened or re-sealed)"
            if abs(row["authority"] * n - round(row["authority"] * n)) > 1e-9:
                return f"FAIL: row seq={row['seq']} -- authority off the {g} grid"
            f = row["field"]
            if f in open_fields:
                return f"FAIL: row seq={row['seq']} field={f} -- follows an open row for the same field (two standing beliefs; honest writes close the predecessor first)"
            if row["k_end"] is None:
                open_fields.add(f)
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
            covered = anchor.get("row_count", 0)
            if len(self.rows) < covered:
                return f"FAIL: row count {len(self.rows)} is below anchor {covered} (rows deleted)"
            if covered > 0 and self.rows[covered - 1]["hash"] != anchor.get("head_hash"):
                return "FAIL: anchored head hash differs (chain rewritten inside the anchored prefix)"
            if anchor.get("birth_hash") is not None:
                if self._birth_hash(self.rows[:covered]) != anchor["birth_hash"]:
                    return "FAIL: anchored birth hash differs (a covered row was rewritten)"
            for seq_s, (k_end, seal) in (anchor.get("closed") or {}).items():
                row = self.rows[int(seq_s)] if int(seq_s) < len(self.rows) else None
                if row is None or row["seq"] != int(seq_s):
                    return f"FAIL: anchored closed row seq={seq_s} is missing"
                if row["k_end"] != k_end or (row.get("close_seal") or "") != seal:
                    return f"FAIL: anchored closed row seq={seq_s} was reopened or re-sealed"
            suffix = len(self.rows) - covered
            if suffix > 0:
                # The anchor certifies the covered prefix only. Rows
                # past it are legal growth, but they are NOT covered
                # by this anchor, and the OK line must say so: a
                # forged append that closes standing rows and opens
                # new ones at self-declared authority chains cleanly,
                # so silence here would bless it. Naming the fields
                # whose standing belief moved makes the append
                # visible to whoever holds the anchor. (Stopping a
                # self-declared 1.0 outright is the authority
                # registry's job, not the anchor's.)
                changed = []
                for field, (seq0, _auth, _src) in (anchor.get("standing") or {}).items():
                    cur = self.standing(field)
                    if cur is None or cur["seq"] != seq0:
                        changed.append(field)
                note = f"; {suffix} row(s) appended after anchor (outside anchor coverage)"
                if changed:
                    note += f"; standing changed after anchor: {', '.join(sorted(changed))}"
                return (f"OK: {len(self.rows)} rows, chain sealed, intervals "
                        f"contiguous, k now {self.k}{note}")
        return f"OK: {len(self.rows)} rows, chain sealed, intervals contiguous, k now {self.k}"
