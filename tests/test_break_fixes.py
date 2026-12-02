"""Attack-reproduction tests for the Dec 1, 2026 break test.

ClaudeAI (The Village Discord) ran a pre-registered break test against
this repo and landed nine attacks. Three were cheap mechanical holes;
this file reproduces those three attacks and proves the fixes hold:

1. Forged k_end: editing only the unhashed k_end fields reopened
   history and verify() said OK. Fix: close seal stamped at closing.
2. Truncation / full-chain rewrite: deleting tail rows, or changing
   a value and re-hashing the whole chain, passed verify(). Fix: an
   external anchor (head hash + row count) that verify() can pin.
3. Silent live mutation: changing a live weight row with no record
   write passed verify_all. Fix: verify_all compares live row hashes
   against the standing record.

The remaining breaks (self-declared authority, new-source overturn,
restoration-dock erosion, bench-policy ceiling) are authority-model
design questions, deliberately not touched here.

ClaudeAI's Dec 2 rerun then aimed three new attacks at those fixes;
TestRerunAttacks reproduces them:

4. Reopen + reseal: the close seal is recomputable from public
   fields, and the old anchor pinned only the head birth hash, so
   reopening birth rows and re-sealing passed even against a
   pre-attack anchor. Fix: seals chain into successor birth hashes
   (prev_seal, checked in knowledge-time order), and the anchor
   pins every row closed at anchor time (k_end + seal) plus a
   birth hash over the covered prefix.
5. Standing-row rewrite: tamper a live weight, write the tampered
   hash into the standing row, re-hash consistently -- verify_all
   passed because it verified without an anchor. Fix: the record
   store keeps anchors taken at consolidation boundaries and
   verify_all checks against them.
6. Playbook path: experiments/playbook.py Bench.verify_all (the
   run_all path) had no live check. Fix: a live row hash must match
   a value sealed in one of its record's intervals; flips to older
   sealed intervals still pass.

Run from ~/workspace/kt-neuron-repo:
    python3 -m unittest discover -s tests -v
"""

import copy
import importlib.util
import os
import unittest

import numpy as np

from kt_bench.consolidation import Consolidator
from kt_bench.linear import KTLinear
from kt_neuron.record import KRecord

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_toy_krecord():
    """The standalone toy at repo root carries its own KRecord copy."""
    spec = importlib.util.spec_from_file_location(
        "kt_neuron_toy", os.path.join(ROOT, "kt_neuron.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.KRecord


def _record_with_history(krecord_cls=KRecord):
    """Three seated beliefs for one field: two closed, one standing.

    Rising authority so each replace seats (an equal claim from the
    same source would only reaffirm).
    """
    rec = krecord_cls("kid-break-test")
    rec.open_belief("w1", 1.0, 0.7, "teacher")
    rec.replace("w1", 2.0, 0.8, "teacher")
    rec.replace("w1", 3.0, 0.9, "teacher")
    return rec


def _rehash_chain(rec):
    """Attacker's thorough rewrite: recompute every link, hash, seal.

    Includes the seal chain: each row's prev_seal is reset to the
    running last seal before its hash is recomputed, so the result
    is a fully self-consistent chain an unanchored verify() accepts.
    """
    prev = "GENESIS"
    last_seal = ""
    for row in rec.rows:
        row["prev_hash"] = prev
        if "prev_seal" in row:
            row["prev_seal"] = last_seal
        row["hash"] = rec._hash(row)
        if row["k_end"] is not None:
            row["close_seal"] = rec._close_seal(row)
            last_seal = row["close_seal"]
        prev = row["hash"]


class TestCloseSeal(unittest.TestCase):
    def test_normal_close_open_flow_verifies(self):
        rec = _record_with_history()
        self.assertTrue(rec.verify().startswith("OK"))
        self.assertTrue(rec.verify(anchor=rec.anchor()).startswith("OK"))

    def test_reopen_by_clearing_k_end_fails(self):
        # Claude's attack shape: a field with exactly two rows; clear
        # the closed row's k_end so history "reopens" with two
        # standing rows and no contiguity break to catch it.
        rec = KRecord("kid-reopen")
        rec.open_belief("w1", 1.0, 0.8, "teacher")
        rec.replace("w1", 2.0, 0.9, "teacher")
        self.assertTrue(rec.verify().startswith("OK"))
        rec.rows[0]["k_end"] = None
        result = rec.verify()
        self.assertTrue(result.startswith("FAIL"), result)
        self.assertIn("close seal", result)

    def test_forged_k_end_value_fails(self):
        rec = _record_with_history()
        rec.rows[0]["k_end"] += 5  # move the closing, keep it plausible
        result = rec.verify()
        self.assertTrue(result.startswith("FAIL"), result)
        self.assertIn("close seal", result)

    def test_missing_close_seal_fails(self):
        rec = _record_with_history()
        del rec.rows[0]["close_seal"]
        result = rec.verify()
        self.assertTrue(result.startswith("FAIL"), result)
        self.assertIn("missing its close seal", result)

    def test_toy_krecord_carries_the_same_fix(self):
        rec = _record_with_history(_load_toy_krecord())
        self.assertTrue(rec.verify().startswith("OK"))
        rec.rows[0]["k_end"] = None
        self.assertTrue(rec.verify().startswith("FAIL"))


class TestHeadAnchor(unittest.TestCase):
    def test_anchor_shape(self):
        rec = _record_with_history()
        a = rec.anchor()
        self.assertEqual(a["row_count"], 3)
        self.assertEqual(a["head_hash"], rec.rows[-1]["hash"])
        self.assertEqual(a["kid"], "kid-break-test")
        empty = KRecord("kid-empty").anchor()
        self.assertEqual(empty["head_hash"], "GENESIS")
        self.assertEqual(empty["row_count"], 0)

    def test_untouched_record_passes_its_anchor(self):
        rec = _record_with_history()
        self.assertTrue(rec.verify(anchor=rec.anchor()).startswith("OK"))

    def test_deleted_tail_rows_fail_against_anchor(self):
        rec = _record_with_history()
        a = rec.anchor()
        rec.rows.pop()  # delete the standing row
        rec.rows.pop()  # and the one before it
        # The truncated chain is internally consistent...
        self.assertTrue(rec.verify().startswith("OK"))
        # ...but the external anchor catches it.
        result = rec.verify(anchor=a)
        self.assertTrue(result.startswith("FAIL"), result)

    def test_full_chain_rewrite_fails_against_anchor(self):
        rec = _record_with_history()
        a = rec.anchor()
        rec.rows[0]["value"] = 999.0  # change history...
        _rehash_chain(rec)            # ...and re-hash it consistently
        self.assertTrue(rec.verify().startswith("OK"))
        result = rec.verify(anchor=a)
        self.assertTrue(result.startswith("FAIL"), result)
        self.assertIn("head hash", result)

    def test_wrong_kid_anchor_fails(self):
        rec = _record_with_history()
        a = rec.anchor()
        a["kid"] = "kid-someone-else"
        self.assertTrue(rec.verify(anchor=a).startswith("FAIL"))


class TestLiveVsStanding(unittest.TestCase):
    def setUp(self):
        self.layer = KTLinear(6, 4, np.random.default_rng(7))
        self.con = Consolidator([("fc", self.layer)])

    def test_consolidated_state_passes(self):
        self.con.consolidate()
        self.assertTrue(self.con.all_ok())

    def test_live_mutation_without_record_write_fails(self):
        self.con.consolidate()
        self.assertTrue(self.con.all_ok())
        self.layer.W[1, 0] += 1.0  # live weight changed, no record write
        results = dict(((layer, row), result)
                       for layer, row, result in self.con.verify_all())
        self.assertTrue(results[("fc", 1)].startswith("FAIL"),
                        results[("fc", 1)])
        self.assertIn("live row hash", results[("fc", 1)])
        self.assertTrue(results[("fc", 0)].startswith("OK"))
        self.assertFalse(self.con.all_ok())

    def test_reconsolidation_reseats_and_passes(self):
        self.con.consolidate()
        self.layer.W[1, 0] += 1.0
        self.assertFalse(self.con.all_ok())
        self.con.consolidate()  # the change is now seated on the record
        self.assertTrue(self.con.all_ok())

    def test_birth_state_passes_before_any_consolidation(self):
        # Born registered: standing holds the birth hash, live matches.
        self.assertTrue(self.con.all_ok())


class TestPositiveControls(unittest.TestCase):
    def test_deepcopy_of_untouched_record_verifies(self):
        rec = _record_with_history()
        twin = copy.deepcopy(rec)
        self.assertTrue(twin.verify(anchor=rec.anchor()).startswith("OK"))

    def test_anchor_tracks_growth(self):
        # The anchor pins a PREFIX: append-only growth after the
        # anchor was taken still passes against it, because the
        # covered rows are untouched. Tampering inside the covered
        # prefix fails (see TestRerunAttacks).
        rec = _record_with_history()
        a1 = rec.anchor()
        rec.replace("w1", 4.0, 0.9, "teacher-returns")
        self.assertTrue(rec.verify(anchor=rec.anchor()).startswith("OK"))
        self.assertTrue(rec.verify(anchor=a1).startswith("OK"))


class TestRerunAttacks(unittest.TestCase):
    """ClaudeAI's Dec 2 rerun: three attacks aimed at the fixes.

    1. Reopen + reseal: the close seal is recomputable from public
       fields, and the old anchor pinned only the head birth hash,
       so reopening birth rows and re-sealing passed even against a
       pre-attack anchor. Fix: seals chain into successor birth
       hashes (prev_seal), and the anchor carries a state hash over
       every row's k_end and seal.
    2. Rewrite the standing row to match a tampered live weight and
       re-hash: Consolidator.verify_all passed because it verified
       without an anchor. Fix: the store keeps anchors taken at
       consolidation and verifies against them.
    3. experiments/playbook.py Bench.verify_all (the run_all path)
       had no live check at all. Fix: live hash must match a sealed
       interval value (flips to older sealed intervals still pass).
    """

    def test_reopen_and_reseal_fails_against_preattack_anchor(self):
        rec = _record_with_history()
        a = rec.anchor()
        # Attack: reopen the birth row (clear k_end, drop its seal so
        # no "open row carries a seal" trip), then re-seal the newest
        # closed row after moving its k_end.
        rec.rows[0]["k_end"] = None
        del rec.rows[0]["close_seal"]
        rec.rows[1]["k_end"] += 1
        rec.rows[1]["close_seal"] = rec._close_seal(rec.rows[1])
        result = rec.verify(anchor=a)
        self.assertTrue(result.startswith("FAIL"), result)

    def test_reopen_breaks_seal_chain_without_anchor(self):
        rec = _record_with_history()
        rec.rows[0]["k_end"] = None
        del rec.rows[0]["close_seal"]
        result = rec.verify()
        self.assertTrue(result.startswith("FAIL"), result)
        self.assertIn("prev_seal", result)

    def test_reseal_alone_fails_against_anchor(self):
        rec = _record_with_history()
        a = rec.anchor()
        # Move the newest closed row's k_end and recompute its seal
        # correctly. Birth hashes and row count are untouched, so
        # only the state hash can catch this.
        rec.rows[1]["k_end"] += 1
        rec.rows[1]["close_seal"] = rec._close_seal(rec.rows[1])
        result = rec.verify(anchor=a)
        self.assertTrue(result.startswith("FAIL"), result)

    def test_standing_rewrite_to_match_tampered_live_fails(self):
        layer = KTLinear(6, 4, np.random.default_rng(7))
        con = Consolidator([("fc", layer)])
        con.consolidate()
        self.assertTrue(con.all_ok())
        # Attack: tamper the live weight, write the tampered hash
        # into the standing row, re-hash the chain consistently.
        layer.W[1, 0] += 1.0
        rec = layer.records[1]
        from kt_bench.linear import row_hash
        rec.standing("row")["value"] = row_hash(layer.W[1], layer.b[1])
        _rehash_chain(rec)
        # Internally consistent: unanchored verify accepts it...
        self.assertTrue(rec.verify().startswith("OK"))
        # ...but the store's consolidation anchor does not.
        results = dict(((l, r), res) for l, r, res in con.verify_all())
        self.assertTrue(results[("fc", 1)].startswith("FAIL"),
                        results[("fc", 1)])
        self.assertFalse(con.all_ok())

    def test_playbook_bench_catches_live_edit(self):
        from experiments.playbook import Bench

        class StubModel:
            def __init__(self, layer):
                self._layer = layer

            def kt_linears(self):
                return [("fc", self._layer)]

        layer = KTLinear(6, 4, np.random.default_rng(7))
        bench = Bench(StubModel(layer))
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)
        layer.W[0, 0] += 1.0  # live edit, no record write
        ok, bad = bench.verify_all()
        self.assertFalse(ok)
        self.assertTrue(any("no sealed interval" in r for _n, _i, r in bad),
                        bad)

    def test_playbook_bench_flip_to_sealed_interval_passes(self):
        from experiments.playbook import Bench
        from kt_bench.linear import row_hash

        class StubModel:
            def __init__(self, layer):
                self._layer = layer

            def kt_linears(self):
                return [("fc", self._layer)]

        layer = KTLinear(6, 4, np.random.default_rng(7))
        bench = Bench(StubModel(layer))
        birth_W = layer.W.copy()
        birth_b = layer.b.copy()
        # Seat a new state on the record (a consolidation in miniature).
        layer.W[0, 0] += 1.0
        rec = layer.records[0]
        status, _row = rec.replace(
            "row", row_hash(layer.W[0], layer.b[0]), 0.9, "consolidation:t")
        self.assertEqual(status, "seated")
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)
        # Flip back to the birth state: live matches an older sealed
        # interval, which is legitimate and must pass.
        layer.W[:] = birth_W
        layer.b[:] = birth_b
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)


if __name__ == "__main__":
    unittest.main()
