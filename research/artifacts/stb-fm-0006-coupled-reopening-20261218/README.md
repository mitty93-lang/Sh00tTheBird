# Coupled terminal reopening certificate
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

The previous certificate over-approximated correlated histories by allowing any option at each stage independently. This extension accepts an explicit layered graph of admissible transitions, excludes infeasible combinations, and returns each possible terminal output with its lexicographically first witness path. An empty graph result shows no compatible history, not classifier abstention. The graph must represent the caller's assumptions; this checker does not infer transitions or train a model.

From this directory run python -m unittest -v. The synthetic exhaustive test enumerates all feasible routes across 4,096 distinct three-edge-layer topologies and verifies output and actual witness against the exact published reopening program. No inference, data or weights are included.
