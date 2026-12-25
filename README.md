# Zero-FSQ

Zero-FSQ (ZFSQ) is a training-free scalar quantizer for audio language models.
It maps each channel of an audio codec’s continuous output to a discrete index
using a calibrated scale and a softsign transform. The quantizer needs no learned codebook.

**Status** — Design complete. Implementation has not started.

The [specification](docs/specs/zfsq_training_free_sq_spec.md) describes the method
and planned experiments. The [implementation plan](docs/plans/zfsq_implementation_plan.md)
tracks progress and explains the repository layout.
