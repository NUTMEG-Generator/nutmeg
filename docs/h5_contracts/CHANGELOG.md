# H5 Contract Changelog

## gst_event_shard 1.0.0

Initial documented contract for GST-derived NUTMEG event shards.

This version documents the current post-repair convention:

- Split groups are event shards such as `train`, `val`, `test`, or `audit`.
- Root `/rate` is reserved for event-intensity rate metadata and is not a split.
- Final-state slot `0` is the outgoing lepton. Remaining kept final-state
  particles are selected by descending hadron momentum before H5 padding.
- Optional event-intensity `/rate` metadata must make row-level group IDs,
  normalization groups, event weights, references, and group stats mutually
  consistent.
- Config-level effective-rate filters are not H5 mutations and should be
  recorded in training or validation configs rather than silently changing this
  file contract.

The first stamping rollout is intentionally deferred until active H5 repairs and
syncs finish.
# 2.0.0

- Require a real root contract stamp on newly converted shards.
- Preserve all raw signed PDGs instead of overwriting rare identities with the
  legacy OTHER sentinel.
- Add the checked-in named-particle registry, dynamic-ion signatures, explicit
  OTHER property payloads, exact integer charge/baryon ledgers, and per-slot
  invariant masses.
