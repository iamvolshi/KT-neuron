# The Knowledge Time Neuron

By Darren Hall.

A weight in today's neural network is a number with no memory. It does not know what it believed, when it believed it, or what it relied on. The Knowledge Time Neuron changes that. Each neuron holds two points of state: a fast trace, live and unrecorded, that forgets; and a slow trace, the sealed append-only record of what it relied on, the what, when and why. Each neuron carries a KID, a 192-bit identifier assigned at birth, an authority value on what it holds, and a scar where it was injured. The handoff between them, at their intersection, is the switch. That two-point mechanism is the novel claim.

## The paper

`ktn-paper-draft.md` (and `ktn-paper-draft.pdf`, 24 pages, 6 figures). Status: Preprint, published November 29, 2026. Zenodo v1.9, DOI 10.5281/zenodo.24568539 (the concept DOI, always resolves to the latest version), and alphaXiv v7, https://www.alphaxiv.org/abs/2611.knowledge-time-stateful-neuron. Built from the author's own record.

The paper presents the neuron, the toy that ran on the night it was conceived, the design for a language model built from it, and the bench that tested the design under real gradient training at small scale. It shows where the mechanism works as specified and where it does not yet win. Those misses stand in the draft as measured.

The paper also sets out the scale logic. A single state gives a single weight. Two states double the weight ability in the same space. The slow trace can hold other memory points, each a different weight point on the authority param. Five are used because those are the five run, 7 points in all. The neuron holds 2 states in each tick, so the combinations are 7 choose 2, which is 21. Refining the granularity multiplies the volume: seating every grid value through the real KRecord path gives 10,001 rows at granularity 0.0001, with 50,025,003 max configurations. One neuron holds 10,001 distinct weight states, so a trillion-parameter model needs only about 100 million neurons, a 99.99% cut in neuron count. Whether the fast trace can hold points has not been considered.

## What is in this repo

- `kt_neuron.py` — the toy. One neuron whose weights and bias are assertions in a K-record. Run it: `python3 kt_neuron.py`.
- `kt_neuron/` — the neuron layer package: KID, record, scar, neuron. 24 tests.
- `kt_bench/` — the bench: KTLinear, small transformer, RecordStore, SnapshotStore, Consolidator, vanilla twin harness.
- `experiments/` — pre-registered experiments and results: Phase 3 (cost, poisoning, the law at scale, abstention, C2C proving ground), Round 3 (signal regulation, tail, tick), and the October 28 three-arm comparison.
- `demo/` — the side-by-side demo: a KT model next to a normal model, same inputs, same injury. See `demo/README.md`.
- `tests/` — 186 test methods.
- `KT-LLM-PLAN.md` — the design record, written October 23, 2026, sealed October 24. It still carries its October 23 STEALTH header as the historical record.
- `KTN-SEAL-2026-10-24.md` — the seal record, hash and date only.
- `WEIGHT-SPACE-PROGRAMMING-RECEIPT-2026-11-05.md` — the priority receipt: MIT CSAIL published the same direction ten days after the author's provisional.
- `ktn-figures/` — the paper's six figures (dark panels, gold lettering) and the script that built them from the bench results.
- `build_ktn_pdf.py` — builds the paper PDF from the draft.

## Reproduce the numbers

Clone the repo and run the toy:

    python3 kt_neuron.py

Every run prints the same three probes. After teaching, input (1, 1) answers 0.886 at signal authority 0.9. After injury, 0.101. After restoration, 0.995, with signal authority at 0.6, not 0.9. Behavior recovers before authority does. The record then verifies clean: 72 rows, chain sealed, intervals contiguous. The tamper test alters one sealed row in a copy and the verification names it.

One thing readers trip on: a source seats once per authority level. Repetition from the same source at the same authority reaffirms; it does not move the weights again. Teaching a compound fact like OR therefore takes several sources, and the (0, 0) probe sitting at 0.562 is the gate working as designed, not the toy failing to learn.

Run the full test suite:

    python3 -m unittest discover -s tests -v

186 test methods, all passing. If you ran it, open an issue with your output. Independent runs are the point of the open repo.

## Independent reproductions

Two people have run this independently and got the same numbers. Bret Gorden ran the demo and reproduced the toy. Neeraj Mishra ran it on Nov 27 and reproduced it too. The repo is open so anyone can do the same.

The record has also been attacked on purpose. Three rounds of adversarial break tests (Dec 1-2, 2026) tried to forge history, rewrite standing beliefs to match tampered weights, append forged beliefs past the anchor, and flip live weights back to poisoned states without a record write. Every attack that landed is reproduced as a test in `tests/test_break_fixes.py` and closed in the commit history (`de38ea2`, `ef90c65`, `b4cc4a5`). The attacks that remain open are named in that file too: they are authority-model design questions (who may write, at what authority), not holes in the chain.

## History

Conceived October 23, 2026. The toy ran the same night. The bench and the side-by-side demo were built October 26. Held dark under a stealth order from October 23. Opened November 26, 2026, on the author's order, after Stanford open-sourced research on the same direction (HumanLM).

## License

Not open source, see LICENSE. The formula and paper are published for reading, citation, and independent verification. The code and other work in this repository are proprietary, all rights reserved.
