"""
HyperClovaX SDK - Python SDK for NAVER Cloud Platform's HyperClovaX LLM API.

This SDK provides a comprehensive, beginner-friendly interface to HyperClovaX models
with extensive documentation, helpful error messages, debug utilities, and simplified
helper methods for common tasks.

Features:
    - Chat completions with multiple models (HCX-005, HCX-007, HCX-DASH-002)
    - Text embeddings for semantic search and similarity
    - Function calling for tool integration
    - Structured JSON output (HCX-007)
    - Thinking mode for enhanced reasoning (HCX-007)
    - Image understanding capabilities
    - Streaming responses
    - Built-in rate limiting and error handling
    - Comprehensive debug logging
    - Async/await support

Quick Start:
    >>> from hyperclovax import HyperClovaX
    >>> 
    >>> # Basic setup
    >>> client = HyperClovaX(api_key="your-api-key")
    >>> 
    >>> # Simple chat
    >>> response = client.simple_chat("Hello, how are you?")
    >>> print(response)
    
    >>> # Advanced usage
    >>> response = client.chat_completion(
    ...     model="hcx-005",
    ...     messages=[{"role": "user", "content": "Explain machine learning"}],
    ...     temperature=0.7
    ... )
    >>> print(response.message.content)

Debug Mode:
    >>> from hyperclovax.debug import enable_debug
    >>> enable_debug("INFO")  # Enable SDK-wide debugging
    >>> 
    >>> # Or use a custom debug logger
    >>> from hyperclovax.debug import DebugLogger
    >>> debug = DebugLogger(level="DEBUG", enable_file_logging=True)
    >>> debug.info("Starting my application")
"""

__version__ = "0.1.0"

from .client import HyperClovaX
from .constants import Model, ThinkingEffort
from .models import (
    Message, Role, TextContent, ImageContent, ImageUrl, DataUri,
    Tool, Function, FunctionParameter, ToolChoice,
    ResponseFormat, ThinkingConfig,
    ChatCompletionRequest, ChatCompletionResponse,
    EmbeddingRequest, EmbeddingResponse,
    Usage, AIFilter
)
from .exceptions import (
    HyperClovaXError, APIError, RateLimitError,
    ValidationError, ModelNotSupportedError,
    AuthenticationError, TokenLimitError, ConfigurationError
)

# Debug utilities (optional import - doesn't break if not used)
try:
    from .debug import DebugLogger, enable_debug, disable_debug, create_debug_logger
    _debug_available = True
except ImportError:
    _debug_available = False

__all__ = [
    # Main client
    "HyperClovaX",
    
    # Constants
    "Model",
    "ThinkingEffort",
    
    # Models
    "Message",
    "Role",
    "TextContent",
    "ImageContent", 
    "ImageUrl",
    "DataUri",
    "Tool",
    "Function",
    "FunctionParameter",
    "ToolChoice",
    "ResponseFormat",
    "ThinkingConfig",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "Usage",
    "AIFilter",
    
    # Exceptions (enhanced with helpful messages)
    "HyperClovaXError",
    "APIError",
    "RateLimitError",
    "ValidationError",
    "ModelNotSupportedError",
    "AuthenticationError",
    "TokenLimitError", 
    "ConfigurationError",
]

# Add debug utilities to __all__ if available
if _debug_available:
    __all__.extend([
        "DebugLogger",
        "enable_debug", 
        "disable_debug",
        "create_debug_logger"
    ])