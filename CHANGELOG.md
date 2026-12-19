# Changelog

All notable changes to `evolve-loop` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2025-12-11

### Added

- Decision queue: promotion and rollback recorded as explicit decisions, never inferred from thresholds.
- Negative-control checks proving the judge can return FAIL.

### Changed

- Metrics that cannot run are reported as pending instead of estimated.
- Ruler thresholds marked reference-only.

## [0.5.0] - 2025-11-03

### Added

- External recomputation of evidence for integrity and regression tasks.
- Failure attribution feeding the next agenda.

## [0.4.0] - 2025-09-21

### Added

- Agenda scoring by value, verifiability and cost.
- Rejection of items without an objective criterion.

## [0.3.0] - 2025-08-05

### Added

- Ledger append-only format and rollback pointers.
- Daily sweep script.

## [0.2.0] - 2025-06-28

### Added

- Self-evaluation harness with frozen ruler.

## [0.1.0] - 2025-06-12

### Added

- Initial framework skeleton.

[Unreleased]: https://github.com/chenkekun/evolve-loop/commits/main
