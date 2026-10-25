"""Plug-and-play model adapters.

Public surface:

    ModelAdapter             --- the abstract contract (subclass for a new model family)
    Community                --- the family-agnostic community context
    MaskedLMAdapter          --- adapter for masked-LM checkpoints
    load_adapter             --- load an adapter from a checkpoint PATH
    load_model               --- load an adapter by NAME from configs/models.yaml
    list_models              --- list the registered models (+ which are synced)
    register_adapter         --- register a new adapter family for auto-detection
    AdapterError             --- malformed-input error
    CheckpointDetectionError --- checkpoint could not be mapped to an adapter

Class names are plain and unprefixed: ``Config``, ``Paths``,
``CommunityDataset``, ``MaskedLMAdapter``.
"""
from core.adapter.base import (
    AdapterError,
    CheckpointDetectionError,
    Community,
    ModelAdapter,
)
from core.adapter.loader import (
    describe_checkpoint,
    load_adapter,
    register_adapter,
    registered_adapters,
)
from core.adapter.mlm_adapter import MaskedLMAdapter
from core.adapter.registry import list_models, load_model

__all__ = [
    "ModelAdapter",
    "Community",
    "MaskedLMAdapter",
    "load_adapter",
    "describe_checkpoint",
    "load_model",
    "list_models",
    "register_adapter",
    "registered_adapters",
    "AdapterError",
    "CheckpointDetectionError",
]
