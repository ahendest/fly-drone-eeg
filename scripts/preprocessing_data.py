"""
Real-time preprocessing adapter for legacy scripts.
"""

from bci.preprocessing_fixed import FixedRealTimePreprocessor


class RealTimePreprocessor:
    """
    Thin wrapper that exposes a legacy API expected by scripts.
    """

    def __init__(self, sample_rate=250):
        self._impl = FixedRealTimePreprocessor(sample_rate=sample_rate)

    def process_sample(self, sample_dict):
        return self._impl.process_sample(sample_dict)

    def get_current_features(self):
        return self._impl.get_discrete_features()

    def reset(self):
        self._impl.reset()

    def get_status(self):
        return self._impl.get_status()


__all__ = ["RealTimePreprocessor"]
