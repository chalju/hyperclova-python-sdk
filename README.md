# HyperClovaX SDK

Python SDK for NAVER Cloud Platform's HyperClovaX LLM API

## Features

- 🤖 **Multiple Models Support**: HCX-007 (Thinking), HCX-005 (Vision), HCX-DASH-002 (Lightweight)
- 🧠 **Thinking Mode**: Advanced reasoning with configurable thinking effort levels
- 👁️ **Vision Capabilities**: Process and analyze images with HCX-005
- 🔧 **Function Calling**: Dynamic function execution for enhanced capabilities
- 📊 **Structured Output**: Get responses in predefined JSON schemas
- 🔢 **Text Embeddings**: Generate 1024-dimensional vectors for semantic search
- 🌊 **Streaming Support**: Real-time token streaming for responsive applications
- ⏱️ **Rate Limiting**: Built-in rate limiter respecting API limits
- ⚡ **Async Support**: Both synchronous and asynchronous operations

## Installation

### From Source (Development)

```bash
# Clone the repository
git clone https://github.com/chalju/hyperclova-python-sdk.git
cd hyperclova-python-sdk

# Install with uv
uv pip install -e .

# Or install with pip
pip install -e .
```

### From PyPI (when published)

```bash
# Using uv
uv add hyperclovax

# Using pip
pip install hyperclovax
```

## Quick Start

```python
from hyperclovax import HyperClovaX, Model, Message, Role

# Initialize client
client = HyperClovaX(api_key="your-api-key")  # Or use HYPERCLOVAX_API_KEY env var

# Simple chat completion
messages = [
    Message(role=Role.USER, content="Hello, how are you?")
]

response = client.chat_completion(
    model=Model.HCX_DASH_002,
    messages=messages,
    max_tokens=100
)

print(response.message.content)
```

## Model Specifications

**Important**: Model names must be used in uppercase (`"HCX-005"`, `"HCX-007"`, `"HCX-DASH-002"`)

| Model            | Max Input | Max Output | Features                                      |
| ---------------- | --------- | ---------- | --------------------------------------------- |
| **HCX-007**      | 128,000   | 32,768     | Thinking, Structured Output, Function Calling |
| **HCX-005**      | 128,000   | 4,096      | Vision, Function Calling                      |
| **HCX-DASH-002** | 32,000    | 4,096      | Lightweight, Fast                             |
| **Embedding v2** | 8,192     | -          | 1024-dimensional vectors                      |

### Rate Limits

| Model        | QPM | TPM    |
| ------------ | --- | ------ |
| HCX-007      | 60  | 60,000 |
| HCX-005      | 60  | 60,000 |
| HCX-DASH-002 | 90  | 80,000 |
| Embedding v2 | 60  | 40,000 |

## Usage Examples

### HCX-007 with Thinking

```python
from hyperclovax import HyperClovaX, Model, ThinkingEffort, Message, Role

client = HyperClovaX()

messages = [
    Message(role=Role.USER, content="Solve this puzzle: A farmer has 17 sheep. All but 9 die. How many are left?")
]

response = client.chat_completion(
    model=Model.HCX_007,
    messages=messages,
    thinking_effort=ThinkingEffort.MEDIUM,  # Options: NONE, LOW, MEDIUM, HIGH
    max_completion_tokens=10240,
    temperature=0.2
)

print(f"Answer: {response.message.content}")
if hasattr(response.message, 'thinking_content'):
    print(f"Thinking process: {response.message.thinking_content}")
```

### HCX-005 with Vision

```python
from hyperclovax import HyperClovaX, Model, Message, Role, TextContent, ImageContent, ImageUrl

client = HyperClovaX()

messages = [
    Message(
        role=Role.USER,
        content=[
            ImageContent(
                type="image_url",
                image_url=ImageUrl(url="https://example.com/image.jpg")
            ),
            TextContent(
                type="text",
                text="What's in this image?"
            )
        ]
    )
]

response = client.chat_completion(
    model=Model.HCX_005,
    messages=messages,
    max_tokens=200
)

print(response.message.content)
```

### Function Calling

```python
from hyperclovax import HyperClovaX, Model, Message, Role, Tool, Function, FunctionParameter

client = HyperClovaX()

# Define a function
weather_tool = Tool(
    type="function",
    function=Function(
        name="get_weather",
        description="Get current weather for a location",
        parameters=FunctionParameter(
            type="object",
            properties={
                "location": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            required=["location"]
        )
    )
)

messages = [
    Message(role=Role.USER, content="What's the weather in Seoul?")
]

response = client.chat_completion(
    model=Model.HCX_005,
    messages=messages,
    tools=[weather_tool],
    tool_choice="auto",
    max_tokens=1024
)

if response.message.tool_calls:
    # Model wants to call the function
    tool_call = response.message.tool_calls[0]
    print(f"Function: {tool_call['function']['name']}")
    print(f"Arguments: {tool_call['function']['arguments']}")
```

### Structured Output (HCX-007 Only)

```python
from hyperclovax import HyperClovaX, Model, Message, Role, ResponseFormat, ThinkingEffort
import json

client = HyperClovaX()

# Define output schema
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "email": {"type": "string", "format": "email"}
    },
    "required": ["name", "age", "email"]
}

messages = [
    Message(role=Role.USER, content="John Doe is 30 years old. His email is john@example.com")
]

response = client.chat_completion(
    model=Model.HCX_007,
    messages=messages,
    response_format=ResponseFormat(type="json_schema", schema=schema),
    thinking_effort=ThinkingEffort.NONE,  # Must be NONE for structured output
    max_completion_tokens=200
)

data = json.loads(response.message.content)
print(json.dumps(data, indent=2))
```

### Text Embedding

```python
from hyperclovax import HyperClovaX

client = HyperClovaX()

text = "HyperClovaX is an advanced language model."
response = client.embedding(text)

print(f"Embedding dimensions: {len(response.embedding)}")  # 1024
print(f"Input tokens: {response.input_tokens}")
```

### Streaming

```python
from hyperclovax import HyperClovaX, Model, Message, Role

client = HyperClovaX()

messages = [
    Message(role=Role.USER, content="Count from 1 to 5.")
]

stream = client.chat_completion(
    model=Model.HCX_DASH_002,
    messages=messages,
    max_tokens=100,
    stream=True
)

for chunk in stream:
    if "message" in chunk and chunk["message"].get("content"):
        print(chunk["message"]["content"], end="", flush=True)
```

## Important Notes

### Request Validation

The SDK automatically validates your requests to catch common errors before sending them to the API:

- **Function Calling**: Validates that `max_tokens` ≥ 1024 when using tools
- **Request Size**: Ensures request body doesn't exceed 50MB limit
- **System Messages**: Checks that only one system message is present per request
- **Feature Compatibility**: Validates model supports requested features (thinking, vision, etc.)
- **Parameter Conflicts**: Detects incompatible parameter combinations (e.g., thinking with structured output)

### Model-Specific Parameters

- **HCX-007**: Uses `max_completion_tokens` instead of `max_tokens`
- **HCX-005, HCX-DASH-002**: Use `max_tokens`
- **Thinking & Structured Output**: Cannot be used together (except with `thinking_effort="none"`)
- **Function Calling**: Requires `max_tokens` ≥ 1024
- **Dynamic Timeouts**: SDK automatically adjusts timeouts based on thinking effort (60-300 seconds)

### Limitations

- **Structured Output**: Only supported by HCX-007
- **Vision**: Only supported by HCX-005 (max 5 images per request, 1 per turn)
- **Function Calling**: Not supported by HCX-DASH-002
- **Thinking**: Only supported by HCX-007
- **Request Size**: Maximum request body size is 50MB
- **System Messages**: Only one system message allowed per request

## Testing

Run tests with pytest:

```bash
# Set your API key
export HYPERCLOVAX_API_KEY="your-api-key"

# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_hcx_007.py

# Run with verbose output
pytest -v tests/
```

## Convenience Methods

The SDK provides several convenience methods for common use cases:

```python
# Simple text-only chat
response = client.simple_chat(
    model=Model.HCX_005,
    user_message="Explain quantum computing",
    max_tokens=500
)

# Question with context
response = client.ask_with_context(
    model=Model.HCX_007,
    context="Python is a high-level programming language...",
    question="What are the main features?",
    max_completion_tokens=1000
)

# Continue a conversation
response = client.continue_conversation(
    model=Model.HCX_DASH_002,
    messages=previous_messages,
    new_message="Tell me more about that",
    max_tokens=200
)

# Analyze image with text (HCX-005 only)
response = client.analyze_image_with_text(
    image_url="https://example.com/chart.png",
    prompt="What trends do you see in this chart?",
    max_tokens=500
)
```

## Advanced Configuration

```python
from hyperclovax import HyperClovaX

# Custom configuration
client = HyperClovaX(
    api_key="your-api-key",
    base_url="https://custom-endpoint.com",  # Custom endpoint
    request_id="custom-request-id",          # Request tracking
    enable_rate_limiting=True,                # Client-side rate limiting
    timeout=60.0                              # Request timeout
)

# Use with context manager
with HyperClovaX() as client:
    response = client.chat_completion(...)

# Async usage
import asyncio

async def main():
    client = HyperClovaX()
    response = await client.achat_completion(...)
    await client.aclose()

asyncio.run(main())
```

## Error Handling

```python
from hyperclovax import (
    HyperClovaX,
    APIError,
    RateLimitError,
    ModelNotSupportedError,
    ValidationError,
    TokenLimitError
)

try:
    response = client.chat_completion(...)
except RateLimitError as e:
    print(f"Rate limit exceeded: {e}")
    print(f"Retry after: {e.retry_after} seconds")
except ModelNotSupportedError as e:
    print(f"Model {e.model} doesn't support {e.feature}")
except ValidationError as e:
    print(f"Invalid input: {e}")
except TokenLimitError as e:
    print(f"Token limit exceeded: {e}")
except APIError as e:
    print(f"API error {e.status_code}: {e}")
```

## Debugging

For debugging API requests and responses, you can enable debug mode:

```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Or use the debug utility
from hyperclovax.debug import enable_debug
enable_debug()

# This will log all requests and responses for troubleshooting
```

## Environment Variables

- `HYPERCLOVAX_API_KEY`: Your API key for authentication
- `HYPERCLOVAX_DEBUG`: Set to "true" to enable debug logging

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues and questions, please use the GitHub issue tracker.
