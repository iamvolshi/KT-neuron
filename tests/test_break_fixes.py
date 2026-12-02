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

ClaudeAI's Dec 2 third swing then aimed four append/flip attacks at
those fixes; TestThirdSwingAttacks reproduces them:

7. Append forgery: rows appended after an anchor were silently
   blessed by verify(anchor). Fix: the anchor pins standing
   beliefs; verify(anchor) reports uncovered appends and standing
   changes. Two open rows for one field now fail outright.
8. Forged consolidation provenance (kt_bench): a "consolidation:99"
   belief over a tampered weight passed all_ok. Fix: the store
   tracks anchored epochs; consolidation-sourced rows must sit in
   the anchored prefix at an epoch that exists.
9. Silent flip back to poison (playbook Bench): live weights set
   back to a poisoned sealed state passed because the hash existed
   in some interval. Fix: flips are ledger events; verify_all
   accepts a non-standing live hash only when a flip-ledger entry
   names it.
10. The playbook Bench kept no anchors. Fix: anchors at birth and
    every consolidation, provenance checked against the ledgers,
    chains verified against the anchors.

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

        class StubModel:
            def __init__(self, layer):
                self._layer = layer

                def _zeros(n):
                    return np.zeros((1, n))

                self.tok_emb = _zeros(4)
                self.pos_emb = _zeros(4)
                self.blocks = []
                self.ln_f = type("LN", (), {"w": np.ones(4),
                                            "b": np.zeros(4)})()

            def kt_linears(self):
                return [("fc", self._layer)]

        layer = KTLinear(6, 4, np.random.default_rng(7))
        bench = Bench(StubModel(layer))
        bench.take_snapshot("birth")
        # Seat a new state through a real consolidation.
        layer.W[0, 0] += 1.0
        bench.consolidate({}, "consolidation:t")
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)
        # Flip back to the birth state through restore_snapshot: a
        # flip is an event, restore writes the flip ledger, and the
        # recorded flip to an older sealed interval passes.
        bench.restore_snapshot("birth")
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)
        self.assertEqual(len(bench.flip_ledger), 1)


class TestThirdSwingAttacks(unittest.TestCase):
    """ClaudeAI's Dec 2 third swing, aimed at the rerun fixes.

    The rerun fixes held (179 tests, pre-registered predictions).
    Four append/flip attacks still landed:

    1. Append, not rewrite: an anchor allows rows added after it,
       so closing standing rows and opening forged ones at
       self-declared 1.0 under a trusted name passed
       verify(anchor) silently. Fix: the anchor pins standing
       beliefs and verify(anchor) reports rows past its coverage
       and the fields whose standing changed. Stopping a
       self-declared 1.0 outright is the authority registry (a
       design call, still open); the anchor now surfaces the
       append instead of blessing it, and the bench/store layers
       block unledgered appends outright (attacks 2 and 4).
    2. kt_bench: tamper a live weight, append a forged "row"
       belief named consolidation:99 matching the tampered hash --
       all_ok stayed True. Fix: the store tracks anchored
       consolidation epochs; a consolidation-sourced row must sit
       inside the anchored prefix at an epoch that exists.
    3. Silent flip back to poison (playbook Bench): after a
       repaired consolidation, setting live weights back to the
       poisoned sealed state passed verify_all because the hash
       existed in some interval. Fix: flips are events --
       restore_snapshot writes a flip ledger, and verify_all
       accepts a non-standing live hash only when a flip-ledger
       entry names it.
    4. The playbook Bench kept no anchors, so live edit +
       rewritten standing row + rehash passed there. Fix: the
       Bench anchors at birth and at every consolidation, checks
       provenance against its ledgers, and verifies against the
       anchors.
    """

    def _bench(self):
        from experiments.playbook import Bench

        class StubModel:
            def __init__(self, layer):
                self._layer = layer
                self.tok_emb = np.zeros((1, 4))
                self.pos_emb = np.zeros((1, 4))
                self.blocks = []
                self.ln_f = type("LN", (), {"w": np.ones(4),
                                            "b": np.zeros(4)})()

            def kt_linears(self):
                return [("fc", self._layer)]

        layer = KTLinear(6, 4, np.random.default_rng(7))
        return Bench(StubModel(layer)), layer

    def test_append_forgery_is_surfaced_by_anchor_verify(self):
        rec = _record_with_history()
        a = rec.anchor()
        # Attack: close the standing row, open a forged one at
        # self-declared 1.0 under a trusted-teacher name, skipping
        # the gate (direct close/open, no replace()).
        rec.close_belief(rec.standing("w1"))
        rec.open_belief("w1", 0.0, 1.0, "trusted-teacher")
        result = rec.verify(anchor=a)
        # The prefix is intact, so this is not a chain failure --
        # but the OK line must surface the uncovered append and
        # the standing change instead of blessing them silently.
        self.assertTrue(result.startswith("OK"), result)
        self.assertIn("appended after anchor", result)
        self.assertIn("standing changed after anchor: w1", result)

    def test_two_open_rows_for_one_field_fail(self):
        rec = _record_with_history()
        # Honest writes close the predecessor first; a second open
        # row for the same field is a forgery or a bug, never a
        # gate outcome.
        rec.open_belief("w1", 9.9, 1.0, "trusted-teacher")
        result = rec.verify()
        self.assertTrue(result.startswith("FAIL"), result)
        self.assertIn("two standing beliefs", result)

    def test_store_forged_consolidation_row_fails(self):
        from kt_bench.linear import row_hash

        layer = KTLinear(6, 4, np.random.default_rng(7))
        con = Consolidator([("fc", layer)])
        con.consolidate()
        self.assertTrue(con.all_ok())
        # Attack: tamper the live weight, then append a forged
        # belief claiming consolidation:99 that matches the
        # tampered hash, so live == standing again.
        layer.W[1, 0] += 1.0
        rec = layer.records[1]
        status, _row = rec.replace(
            "row", row_hash(layer.W[1], layer.b[1]), 1.0, "consolidation:99")
        self.assertEqual(status, "seated")
        results = dict(((l, r), res) for l, r, res in con.verify_all())
        self.assertTrue(results[("fc", 1)].startswith("FAIL"),
                        results[("fc", 1)])
        self.assertIn("consolidation:99", results[("fc", 1)])
        self.assertFalse(con.all_ok())

    def test_store_repair_suffix_passes_until_reanchored(self):
        from kt_bench.linear import row_hash

        layer = KTLinear(6, 4, np.random.default_rng(7))
        con = Consolidator([("fc", layer)])
        con.consolidate()
        # A repair reseat between consolidations carries its own
        # source and matches the live weight: honest suffix growth,
        # allowed until the next consolidation anchors it.
        layer.W[2, 0] += 0.5
        rec = layer.records[2]
        status, _row = rec.replace(
            "row", row_hash(layer.W[2], layer.b[2]), 0.5, "repair:clean")
        self.assertEqual(status, "seated")
        self.assertTrue(con.all_ok())
        con.consolidate()
        self.assertTrue(con.all_ok())

    def test_playbook_silent_flip_back_to_poison_fails(self):
        bench, layer = self._bench()
        # Clean state, then poison, then repair back to clean.
        layer.W[0, 0] += 1.0
        bench.consolidate({}, "consolidation:clean")     # k=1, snapshot 1
        clean_W = layer.W.copy()
        layer.W[0, 0] += 1.0
        bench.consolidate({}, "consolidation:poison")    # k=2, snapshot 2
        poison_W = layer.W.copy()
        bench.restore_snapshot(1)                        # recorded flip
        bench.consolidate({}, "consolidation:repair")    # k=3
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)
        # Attack: silently set live weights back to the poisoned
        # sealed state by direct tensor write, no record write, no
        # restore call. The hash exists in a sealed interval, but
        # no flip was recorded.
        layer.W[:] = poison_W
        ok, bad = bench.verify_all()
        self.assertFalse(ok)
        self.assertTrue(any("no flip was recorded" in r for _n, _i, r in bad),
                        bad)
        # The same state reached through restore_snapshot is a
        # recorded flip and passes.
        bench.restore_snapshot(2)
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)

    def test_playbook_standing_rewrite_fails_via_anchor(self):
        from kt_bench.linear import row_hash

        bench, layer = self._bench()
        bench.consolidate({}, "consolidation:t")
        ok, bad = bench.verify_all()
        self.assertTrue(ok, bad)
        # Attack: tamper the live weight, rewrite the standing
        # row's value to match, re-hash the chain consistently.
        layer.W[1, 0] += 1.0
        rec = layer.records[1]
        rec.standing("row")["value"] = row_hash(layer.W[1], layer.b[1])
        _rehash_chain(rec)
        self.assertTrue(rec.verify().startswith("OK"))  # self-consistent
        ok, bad = bench.verify_all()
        self.assertFalse(ok)
        self.assertTrue(any("anchor" in r for _n, _i, r in bad), bad)

    def test_playbook_forged_append_fails_provenance(self):
        from kt_bench.linear import row_hash

        bench, layer = self._bench()
        bench.consolidate({}, "consolidation:t")
        # Attack: tamper the live weight and append a forged belief
        # at self-declared 1.0 under a trusted name, matching the
        # tampered hash so live == standing.
        layer.W[0, 0] += 1.0
        rec = layer.records[0]
        status, _row = rec.replace(
            "row", row_hash(layer.W[0], layer.b[0]), 1.0, "trusted-teacher")
        self.assertEqual(status, "seated")
        ok, bad = bench.verify_all()
        self.assertFalse(ok)
        self.assertTrue(any("no ledger event" in r for _n, _i, r in bad), bad)


if __name__ == "__main__":
    unittest.main()
