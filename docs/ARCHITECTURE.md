# Architecture Overview

## Components

- **Ruler** — frozen metric definitions and gates. Thresholds are reference only.
- **Self-evaluation** — computes what can be computed now, marks the rest pending, appends to the ledger.
- **Agenda** — combines read-only sources, scores candidates, and rejects items without an objective criterion.
- **Closed loop** — executes a task, independently recomputes the evidence, attributes failure, and proposes the next item.
- **Vocabulary guard** — append-only id space with retirement instead of reuse.

## Decision model

Promotion and rollback are explicit decision records. With no decision on file the verdict is `pending`; the framework never converts a reference threshold into an automatic outcome.
