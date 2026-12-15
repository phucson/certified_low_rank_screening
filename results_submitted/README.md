# Results of the first submission (frozen)

Outputs of the run behind the tables of the manuscript as submitted to EJOR
(EJOR-D-26-03395). **Nothing writes here.** Every experiment driver and
`run_all.sh` write to `../results/`, which holds the runs of the revision.

- Files in this folder: the run of 14–15 August 2026 (`certproj` 1.2.1, see
  `RUN_MANIFEST.txt`), moved here unchanged from `code/results/` on
  15 December 2026.
- `earlier_snapshot_2026-08-14/`: an earlier copy of the same run (was
  `code/results.pre-run/`). Headline numbers are identical.

Known problems of these numbers, corrected in the revision (see
`Revision_1/REVISION_PLAN.md`, findings and section 5.0):

- the Treasury catalogue had 371 distinct rows at every N (block bootstrap);
- wall-clock figures use a NumPy exact pass as baseline;
- Table 2 reports the median band fraction over all candidates where the cost
  formula needs the mean over unresolved candidates.

To reproduce these files exactly, check out the commit named in
`RUN_MANIFEST.txt` or run the Treasury drivers with
`--treasury-generator block`, writing somewhere else.
