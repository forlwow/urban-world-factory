"""One-library-one-capsule third-party integrations.

Rule: Only ``op.py`` (pure-CPU shell) may be imported by the core scheduler.
Heavy third-party imports MUST stay exclusively inside ``worker.py`` or ``ext/``.
"""
