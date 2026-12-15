# Release process — Sh00tTheBird

## Current stage

Sh00tTheBird is an initial-stage repository for original open-source offerings from Synthicsoft Labs LLC. This document establishes release gates; it is not a software release, test report, license grant, or claim of qualification.

## SUARL continuity gates

1. Reconcile the current main commit, prior objective IDs, open work, receipts and competing claims. Record the exact next objective; do not count a historical or duplicate build as new.
2. Research provenance and acceptance criteria; define a concrete user workflow, original implementation and reproducible verification.
3. Build and test in an isolated workspace. Exercise the actual user-facing entry point, ordinary and invalid inputs, and regression checks. Correct defects and retest. Keep preventative maintenance independent of implementation.
4. For each offering, establish its intended user workflow, a distinct implementation objective, supported inputs and outputs, and a reproducible qualification fixture. Record any upstream components and their redistribution terms.
5. Establish the applicable release-specific license and attribution before public distribution. Do not infer a license from this process document or redistribute artifacts without verified rights.
6. Package the qualified source and permitted deliverables in a versioned directory with documentation, test evidence, manifest and SHA-256 checksums. Keep previous releases immutable.
7. Reconcile the expected main head before integrating. Update the root README and release index with the versioned documentation, quick start and immutable download. Use a single publisher and never force-push.
8. Independently retrieve public artifacts and verify their bytes and checksums before recording publication success. Distinguish source availability, a qualified download, and an independently verified mirror.
9. Retain a dated continuation checkpoint with actual results, unresolved gaps, recovery evidence and the next distinct objective. No scheduler invocation or documentation-only change counts as a completed engineering release.

## Initial release gate

Pending: first distinct implementation objective, applicable licensing, runnable deliverable, qualification evidence, versioned release index and verified download. Until those exist, retain the repository's initial-stage status. Do not manufacture a completed release or change the project scope or cadence.
