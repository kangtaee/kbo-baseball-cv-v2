"""Dataset preparation, leakage auditing, group splitting, and augmentations."""

from kbo_cv.data.augmentations import (
    BroadcastUIMaskTransform,
    DirectionalMotionBlurTransform,
    SyntheticNettingTransform,
)
from kbo_cv.data.group_split import (
    assign_groups,
    materialize_split,
    split_groups,
    verify_no_group_overlap,
)
from kbo_cv.data.leakage_audit import (
    LeakagePair,
    LeakageReport,
    audit_split_leakage,
    compute_dhash,
    hamming_distance,
    parse_frame_timestamp,
)

__all__ = [
    "BroadcastUIMaskTransform",
    "DirectionalMotionBlurTransform",
    "LeakagePair",
    "LeakageReport",
    "SyntheticNettingTransform",
    "assign_groups",
    "audit_split_leakage",
    "compute_dhash",
    "hamming_distance",
    "materialize_split",
    "parse_frame_timestamp",
    "split_groups",
    "verify_no_group_overlap",
]
