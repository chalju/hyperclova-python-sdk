# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

HyperClovaX SDK is a Python SDK for NAVER Cloud Platform's HyperClovaX LLM API. The SDK supports multiple models (HCX-007 with thinking capabilities, HCX-005 with vision, HCX-DASH-002 lightweight), structured output, function calling, embeddings, and streaming.

## Development Commands

### Testing
```bash
# Run all tests (requires HYPERCLOVAX_API_KEY environment variable)
pytest tests/

# Run specific test file
pytest tests/test_hcx_007.py

# Run with verbose output
pytest -v tests/
```

### Installation
```bash
# Install for development with uv
uv pip install -e .

# Install with pip
pip install -e .
```

## Architecture

### Core Structure
- **src/hyperclovax/**: Main package directory
  - `client.py`: Main `HyperClovaX` client class with all API methods
  - `models.py`: Pydantic models for requests/responses
  - `constants.py`: Model configurations, endpoints, and defaults
  - `exceptions.py`: Custom exception classes
  - `rate_limiter.py`: Client-side rate limiting implementation
  - `utils.py`: Utility functions
  - `debug.py`: Debug utilities

### Key Client Methods
- `chat_completion()`: Main method for all chat models
- `embedding()`: Text embedding generation
- `simple_chat()`, `ask_with_context()`, `continue_conversation()`: Convenience methods
- `analyze_image_with_text()`: Vision-specific convenience method

### Model-Specific Considerations

**HCX-007 (Thinking Model)**:
- Uses `max_completion_tokens` instead of `max_tokens`
- Supports `thinking_effort` levels: NONE, LOW, MEDIUM, HIGH
- Supports structured output with `response_format` (only when thinking_effort="none")
- Default completion tokens vary by thinking effort (512-20480)

**HCX-005 (Vision Model)**:
- Uses standard `max_tokens` parameter
- Supports image analysis (max 5 images per request, 1 per turn)
- Supports function calling but not structured output

**HCX-DASH-002 (Lightweight Model)**:
- Uses standard `max_tokens` parameter
- Does not support function calling, structured output, or vision
- Higher rate limits (90 QPM vs 60 QPM)

### Rate Limiting
- Built-in client-side rate limiter respecting API limits
- Model-specific limits defined in `constants.py`
- QPM (Queries Per Minute) and TPM (Tokens Per Minute) limits enforced

### Request Validation
The `_validate_request()` method in client.py enforces model-specific constraints:
- Parameter compatibility checks (e.g., thinking + structured output)
- Token limit validation
- Function calling requirements (max_tokens >= 1024)
- Image content validation for vision models

### Error Handling
Custom exceptions in `exceptions.py`:
- `APIError`: Base API errors
- `RateLimitError`: Rate limit exceeded
- `ModelNotSupportedError`: Feature not supported by model
- `ValidationError`: Invalid input parameters

## Testing Approach
- Tests organized by model type (test_hcx_007.py, test_hcx_005.py, etc.)
- Requires real API key (HYPERCLOVAX_API_KEY environment variable)
- Extended timeout (300s) configured in conftest.py for thinking operations
- Tests cover all major features: basic chat, thinking, vision, function calling, structured output, embeddings

## Important Implementation Details

1. **Dynamic Timeouts**: The client automatically adjusts timeouts based on thinking effort level (60-300 seconds)

2. **Message Content Types**: Vision model uses complex content types (TextContent, ImageContent) while other models use simple string content

3. **Streaming**: Implemented via SSE (Server-Sent Events) with proper chunk parsing

4. **Async Support**: Both sync and async methods available (chat_completion/achat_completion)

5. **Token Estimation**: Uses tiktoken library for client-side token counting