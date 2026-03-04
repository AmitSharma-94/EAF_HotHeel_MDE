"""
Depth model factory — pick a backend by name.
"""

from .depth_anything import DepthAnythingV2
from .midas import MiDaSV3
from .marigold import MarigoldDepth

BACKENDS = {
    'depth_anything': DepthAnythingV2,
    'midas': MiDaSV3,
    'marigold': MarigoldDepth,
}

AVAILABLE = list(BACKENDS.keys())

# Valid model sizes per backend (for CLI help)
MODEL_SIZES = {
    'depth_anything': ['vits', 'vitb', 'vitl'],
    'midas': ['large', 'hybrid', 'swin2', 'beit'],
    'marigold': ['default'],
}


def get_depth_model(backend='depth_anything', model_size='vitl'):
    """
    Create and return a depth model instance.

    Args:
        backend: One of 'depth_anything', 'midas', 'marigold'
        model_size: Model variant (backend-specific, e.g. 'vitl', 'large')

    Returns:
        DepthModel instance (call .load() before .predict())
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. "
                         f"Available: {AVAILABLE}")
    return BACKENDS[backend](model_size=model_size)
