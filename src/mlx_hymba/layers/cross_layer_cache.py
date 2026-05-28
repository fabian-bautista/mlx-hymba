"""Several Hymba layers share K/V projections with previous layers to cut
memory in half. This module hosts the cache structure that lets later layers
reuse the K/V tensors materialized earlier, both during prefill and during
incremental decode.

Lands in Phase 2 (definition) and Phase 5 (incremental cache wiring).
"""
