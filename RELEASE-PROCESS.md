# Sh00tTheBird — full frontier-model release standard

## Scope and release unit

The unit of work is a **complete AI model**, not a feature, individual function, thin wrapper, orchestration tool, isolated adapter, dataset, benchmark, or research-only output. Each model objective must map to a stable named frontier-model catalogue entry and independently usable benign model behavior. Use original engineering or lawfully reusable open-source components, with exact rights. A restricted or proprietary reference does not authorize copying weights, private data, code, restricted access, or safety-control removal.

## SUARL lifecycle

1. Recover the live main head, catalogue, immutable receipts and prior checkpoint; isolate concurrent work and select an unclaimed complete-model objective. Preserve earlier releases.
2. Research the provider's technical report, model card, evaluation methods, rights and published evidence. Record which information is documented and which architecture details are unknown. Define the intended whole-model use envelope, architecture, expected modalities and reproducible acceptance benchmarks.
3. Architect the complete model: applicable tokenizer or preprocessing, learned architecture, training/data pipeline or lawful adaptation with complete runnable resulting weights, inference/runtime, postprocessing, resource requirements and evaluation. Document data rights and privacy, training configuration, seeds, dependencies and upstream attribution. No unauthorized data collection or copying.
4. Implement and execute training or lawful adaptation using available authorized compute. Save resumable checkpoints and full weights. Run actual inference from the complete packaged model, including ordinary and edge-case inputs, reliability, safety and resource checks. No autonomous external targeting, harmful workflows, or removal of safeguards.
5. Compare held-out performance against appropriately matched current frontier references and simpler baselines, including task mix, benchmark version, scoring, split integrity, latency, memory and compute. Record actual results, uncertainty and reproducible commands. Do not assert frontier parity from a small demonstration, synthetic toy benchmark, parameter count or an unmatched comparison.
6. Diagnose failures, improve and retest. Retain intermediate work as a clearly labeled candidate, not a qualified complete-model release; continue independent research and engineering without substituting a smaller standalone feature.
7. Qualify the complete model only when the documented end-to-end acceptance tests, evidence, reproducible inference and applicable safety and rights checks pass. A frontier-class claim separately requires comparative measured evidence. Publish only free, legally redistributable model artifacts and source.
8. Package versioned architecture/configuration, complete usable weights (including all shards or a reproducible compatible permitted distribution), preprocessing assets, inference code, training/adaptation scripts and configuration, dataset provenance and permitted data, model card, tests, evaluation results, example inputs/outputs, license, notice, SBOM where relevant, and SHA-256 manifests. No paid API, key or proprietary hosted dependency may be required for the released local model.
9. Integrate using an expected-head non-forced update and a single publisher. Update the root README with a clear model section, versioned guide, download and evaluation link; update the machine-readable catalogue, release index and discovery index. Preserve historical records.
10. Verify source and all downloadable artifacts independently by exact bytes and checksums. Record only actually verified mirrors, distribution and inference outcomes. Retain durable resume state and next distinct objective. Scheduler completion or a documentation-only change is not model completion.

## Qualification state

Track reference_identified → researched → specified → training/integration → evaluating → qualified → published_verified. Maintain evidence for transitions. Record frontier benchmark status separately: not_evaluated, below_reference, comparable, or exceeded with supporting measurements. A complete candidate that does not meet the target is not a frontier-qualified release. No first model release is recorded at initialization.

## Per-cycle public evidence

Each actual cycle appends a safe public receipt at its immutable path under research/cycles, whether an experiment improves the result, misses a gate, or is blocked. Update research/index.json without changing earlier receipt bytes. Use the nominal slot for chronology and distinguish publication date, fit/calibration/test roles, baseline, outcome and acceptance state. Historical recovery is additive; never assume an absent event ran. Include redistributable artifacts only when the exact rights and scope are verified, not just because a hash exists. A private or unqualified artifact stays private, and its public evidence receipt does not confer model, default or frontier qualification. The complete-model release catalogue remains separate.
