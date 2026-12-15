"""Data intake: templates, the mapping-driven adapter, and the data checks.

Nothing here changes a model. A real source is mapped into the contract tables by a mapping
file in `mappings/` (outside the frozen fingerprint, D-24), so adding a source never changes
the specification. Every assumption the mapping makes is written to the intake log.
"""
