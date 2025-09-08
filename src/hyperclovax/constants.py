"""Constants and configurations for HyperClovaX SDK."""

from enum import Enum
from typing import Dict, Any


class Model(str, Enum):
    """Available HyperClovaX models."""
    HCX_007 = "HCX-007"  # Thinking model
    HCX_005 = "HCX-005"  # Vision model
    HCX_DASH_002 = "HCX-DASH-002"  # Lightweight model


class ThinkingEffort(str, Enum):
    """Thinking effort levels for HCX-007."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# API Endpoints
BASE_URL = "https://clovastudio.stream.ntruss.com"
CHAT_COMPLETIONS_ENDPOINT = "/v3/chat-completions"
EMBEDDING_ENDPOINT = "/v1/api-tools/embedding/v2"

# Model Configurations
MODEL_CONFIGS: Dict[Model, Dict[str, Any]] = {
    Model.HCX_007: {
        "max_input_tokens": 128000,
        "max_output_tokens": 32768,
        "supports_thinking": True,
        "supports_structured_output": True,  # Confirmed: works with thinking.effort=none and response_format (snake_case)
        "supports_function_calling": True,
        "supports_images": False,
        "qpm": 60,
        "tpm": 60000,
        "default_max_completion_tokens": {
            ThinkingEffort.NONE: 512,
            ThinkingEffort.LOW: 5120,
            ThinkingEffort.MEDIUM: 10240,
            ThinkingEffort.HIGH: 20480,
        }
    },
    Model.HCX_005: {
        "max_input_tokens": 128000,
        "max_output_tokens": 4096,
        "supports_thinking": False,
        "supports_structured_output": False,
        "supports_function_calling": True,
        "supports_images": True,
        "max_images_per_request": 5,
        "max_images_per_turn": 1,
        "qpm": 60,
        "tpm": 60000,
    },
    Model.HCX_DASH_002: {
        "max_input_tokens": 32000,
        "max_output_tokens": 4096,
        "supports_thinking": False,
        "supports_structured_output": False,
        "supports_function_calling": False,
        "supports_images": False,
        "qpm": 90,
        "tpm": 80000,
    },
}

# Embedding Configuration
EMBEDDING_CONFIG = {
    "max_input_tokens": 8192,
    "output_dimensions": 1024,
    "qpm": 60,
    "tpm": 40000,
}

# Default parameters
DEFAULT_TEMPERATURE = 0.5
DEFAULT_TOP_P = 0.8
DEFAULT_TOP_K = 0
DEFAULT_REPETITION_PENALTY = 1.1

# Timeout configurations
DEFAULT_TIMEOUT = 60.0
THINKING_TIMEOUTS = {
    ThinkingEffort.NONE: 60.0,
    ThinkingEffort.LOW: 120.0,
    ThinkingEffort.MEDIUM: 180.0,
    ThinkingEffort.HIGH: 300.0,  # 5 minutes for high thinking effort
}