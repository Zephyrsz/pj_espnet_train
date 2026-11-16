"""Compatibility import for the shared VITS inference weight format."""
import _shared
from checkpoint_tools.inference_weights import (
    FORMAT, ESPNET_COMMIT, REMOVED_PREFIXES, KEPT_PREFIXES,
    inference_state, prune_training_modules, load_weights,
)
