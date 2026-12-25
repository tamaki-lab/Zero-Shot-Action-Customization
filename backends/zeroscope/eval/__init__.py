"""
Evaluation metrics module
Computes Text Alignment and Temporal Consistency
"""

from .text_alignment import calculate_text_alignment
from .temporal_consistency import calculate_temporal_consistency

__all__ = ["calculate_text_alignment", "calculate_temporal_consistency"]
