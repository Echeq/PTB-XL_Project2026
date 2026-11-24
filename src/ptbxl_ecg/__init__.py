"""PTB-XL multi-label ECG classification (course project).

A modular monolith: one installable package, one deployable artifact, with
explicit module boundaries.

Dependency direction (enforced by convention, see docs/04_ARCHITECTURE.md):

    cli ──▶ data ──▶ domain ◀── training
     │        │         ▲          │
     └────────┴─────────┴──────────┘

    core  ◀── everything (no module imports from cli)

`domain` holds pure logic (labels, splits, metrics) with no file or GPU access,
which is what makes it testable and trustworthy.
"""

__version__ = "0.1.0"
