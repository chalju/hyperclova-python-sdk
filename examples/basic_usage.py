"""Basic usage examples for HyperClovaX SDK."""

import os
from hyperclovax import HyperClovaX, Model, ThinkingEffort, Message, Role

# Set your API key as environment variable: HYPERCLOVAX_API_KEY
# Or pass it directly to the client


def example_basic_chat():
    """Basic chat completion example."""
    print("=== Basic Chat Example ===")
    
    client = HyperClovaX()
    
    messages = [
        Message(role=Role.SYSTEM, content="You are a helpful assistant."),
        Message(role=Role.USER, content="What is the capital of South Korea?")
    ]
    
    response = client.chat_completion(
        model=Model.HCX_DASH_002,  # Lightweight model for simple tasks
        messages=messages,
        max_tokens=100,
        temperature=0.3
    )
    
    print(f"Assistant: {response.message.content}")
    print(f"Tokens used: {response.usage.total_tokens}")


def example_thinking_model():
    """Example using HCX-007 with thinking."""
    print("\n=== Thinking Model Example ===")
    
    client = HyperClovaX()
    
    messages = [
        Message(
            role=Role.USER,
            content="Explain why the sum of angles in a triangle is 180 degrees."
        )
    ]
    
    response = client.chat_completion(
        model=Model.HCX_007,
        messages=messages,
        thinking_effort=ThinkingEffort.MEDIUM,
        max_completion_tokens=10240,
        temperature=0.2
    )
    
    print(f"Assistant: {response.message.content}")
    if hasattr(response.message, 'thinking_content'):
        print(f"\nThinking process: {response.message.thinking_content[:200]}...")


def example_vision_model():
    """Example using HCX-005 with image input."""
    print("\n=== Vision Model Example ===")
    
    from hyperclovax import TextContent, ImageContent, ImageUrl
    
    client = HyperClovaX()
    
    # Using image URL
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
                    text="What do you see in this image?"
                )
            ]
        )
    ]
    
    response = client.chat_completion(
        model=Model.HCX_005,
        messages=messages,
        max_tokens=200,
        temperature=0.5
    )
    
    print(f"Assistant: {response.message.content}")


def example_embedding():
    """Example of text embedding."""
    print("\n=== Embedding Example ===")
    
    client = HyperClovaX()
    
    text = "HyperClovaX is an advanced language model developed by NAVER."
    
    response = client.embedding(text)
    
    print(f"Text: {text}")
    print(f"Embedding dimensions: {len(response.embedding)}")
    print(f"First 10 values: {response.embedding[:10]}")
    print(f"Input tokens: {response.input_tokens}")


def example_streaming():
    """Example of streaming response."""
    print("\n=== Streaming Example ===")
    
    client = HyperClovaX()
    
    messages = [
        Message(role=Role.USER, content="Count from 1 to 5 slowly.")
    ]
    
    stream = client.chat_completion(
        model=Model.HCX_DASH_002,
        messages=messages,
        max_tokens=100,
        temperature=0.3,
        stream=True
    )
    
    print("Assistant: ", end="")
    for chunk in stream:
        if "message" in chunk and chunk["message"].get("content"):
            print(chunk["message"]["content"], end="", flush=True)
    print()


def example_multi_turn_conversation():
    """Example of multi-turn conversation."""
    print("\n=== Multi-turn Conversation Example ===")
    
    client = HyperClovaX()
    
    messages = [
        Message(role=Role.SYSTEM, content="You are a math tutor."),
        Message(role=Role.USER, content="What is a prime number?"),
        Message(
            role=Role.ASSISTANT,
            content="A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself."
        ),
        Message(role=Role.USER, content="Give me the first 5 prime numbers.")
    ]
    
    response = client.chat_completion(
        model=Model.HCX_005,
        messages=messages,
        max_tokens=100,
        temperature=0.2
    )
    
    print("Conversation:")
    for msg in messages[1:]:  # Skip system message
        role = "User" if msg.role == Role.USER else "Assistant"
        print(f"{role}: {msg.content}")
    print(f"Assistant: {response.message.content}")


def example_with_parameters():
    """Example with various generation parameters."""
    print("\n=== Custom Parameters Example ===")
    
    client = HyperClovaX()
    
    messages = [
        Message(role=Role.USER, content="Write a creative short story about AI.")
    ]
    
    response = client.chat_completion(
        model=Model.HCX_005,
        messages=messages,
        max_tokens=300,
        temperature=0.9,       # High temperature for creativity
        top_p=0.95,           # Nucleus sampling
        top_k=100,            # Top-k sampling
        repetition_penalty=1.3,  # Avoid repetition
        stop=["\n\n"],        # Stop at double newline
        seed=12345            # For reproducibility
    )
    
    print(f"Creative story:\n{response.message.content}")


def example_rate_limiting():
    """Example demonstrating rate limiting."""
    print("\n=== Rate Limiting Example ===")
    
    # Client automatically handles rate limiting
    client = HyperClovaX(enable_rate_limiting=True)
    
    # Make multiple requests
    for i in range(3):
        messages = [
            Message(role=Role.USER, content=f"Hello, this is request {i+1}")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=20,
            temperature=0.5
        )
        
        print(f"Request {i+1}: {response.message.content}")


if __name__ == "__main__":
    # Make sure HYPERCLOVAX_API_KEY environment variable is set
    if not os.getenv("HYPERCLOVAX_API_KEY"):
        print("Please set HYPERCLOVAX_API_KEY environment variable")
        exit(1)
    
    # Run examples
    try:
        example_basic_chat()
        example_thinking_model()
        example_embedding()
        example_streaming()
        example_multi_turn_conversation()
        example_with_parameters()
        example_rate_limiting()
    except Exception as e:
        print(f"Error: {e}")