"""Test async methods for HyperClovaX SDK."""

import os
import pytest
import asyncio
from hyperclovax import HyperClovaX
from hyperclovax.models import Message, TextContent, ImageContent, ImageUrl

# Skip all tests if no API key
pytestmark = pytest.mark.skipif(
    not os.getenv("HYPERCLOVAX_API_KEY"),
    reason="HYPERCLOVAX_API_KEY not set"
)


@pytest.mark.asyncio
async def test_async_simple_chat():
    """Test async simple_chat method."""
    async with HyperClovaX() as client:
        response = await client.asimple_chat("안녕하세요! 간단한 인사를 해주세요.")
        assert isinstance(response, str)
        assert len(response) > 0


@pytest.mark.asyncio
async def test_async_chat_completion_basic():
    """Test basic async chat completion."""
    async with HyperClovaX() as client:
        messages = [
            {"role": "user", "content": "2 + 2는 무엇인가요?"}
        ]
        response = await client.achat_completion(
            model="HCX-005",
            messages=messages,
            max_tokens=100
        )
        assert response.message.content
        assert "4" in response.message.content


@pytest.mark.asyncio
async def test_async_chat_completion_with_system():
    """Test async chat completion with system message."""
    async with HyperClovaX() as client:
        messages = [
            {"role": "system", "content": "You are a helpful math tutor."},
            {"role": "user", "content": "What is 15% of 80?"}
        ]
        response = await client.achat_completion(
            model="HCX-005",
            messages=messages,
            temperature=0.3,
            max_tokens=200
        )
        assert response.message.content
        assert "12" in response.message.content


@pytest.mark.asyncio
async def test_async_ask_with_context():
    """Test async ask_with_context method."""
    async with HyperClovaX() as client:
        context = "파리는 프랑스의 수도입니다. 에펠탑과 루브르 박물관이 유명합니다."
        question = "파리의 유명한 관광지는 무엇인가요?"
        
        response = await client.aask_with_context(
            question=question,
            context=context,
            temperature=0.3,
            max_tokens=200
        )
        assert isinstance(response, str)
        assert "에펠탑" in response or "루브르" in response


@pytest.mark.asyncio
async def test_async_continue_conversation():
    """Test async continue_conversation method."""
    async with HyperClovaX() as client:
        messages = [
            Message(role="user", content="안녕하세요"),
            Message(role="assistant", content="안녕하세요! 무엇을 도와드릴까요?")
        ]
        
        response, updated_messages = await client.acontinue_conversation(
            messages=messages,
            new_message="날씨가 어떤가요?",
            temperature=0.7,
            max_tokens=200
        )
        
        assert isinstance(response, str)
        assert len(updated_messages) == 4  # 2 original + 1 user + 1 assistant
        assert updated_messages[-2].role == "user"
        assert updated_messages[-1].role == "assistant"


@pytest.mark.asyncio
async def test_async_hcx_007_thinking():
    """Test async chat completion with HCX-007 thinking mode."""
    async with HyperClovaX() as client:
        messages = [
            {"role": "user", "content": "15의 20%는 얼마인가요? 계산 과정을 보여주세요."}
        ]
        
        response = await client.achat_completion(
            model="HCX-007",
            messages=messages,
            thinking_effort="medium",
            max_completion_tokens=2000,
            temperature=0.3
        )
        
        assert response.message.content
        assert response.message.thinking_content
        assert "3" in response.message.content


@pytest.mark.asyncio
async def test_async_embedding():
    """Test async embedding generation."""
    async with HyperClovaX() as client:
        text = "This is a test sentence for embedding generation."
        response = await client.aembedding(text)
        
        assert response.embedding
        assert len(response.embedding) > 0
        assert all(isinstance(x, float) for x in response.embedding)


@pytest.mark.asyncio
async def test_async_streaming():
    """Test async streaming chat completion method exists and is callable."""
    # Create client with dummy API key to test method existence
    client = HyperClovaX(api_key="test-key-1234567890123456789012345678")
    
    # Verify streaming method exists and accepts correct parameters
    import inspect
    sig = inspect.signature(client.achat_completion)
    assert 'stream' in sig.parameters
    
    # Test that it's properly marked as async
    assert inspect.iscoroutinefunction(client.achat_completion)
    
    await client.aclose()
    
    # Note: Full streaming test requires actual API key and will be tested manually


@pytest.mark.asyncio 
async def test_async_multiple_requests():
    """Test multiple concurrent async requests."""
    async with HyperClovaX() as client:
        tasks = [
            client.asimple_chat("안녕하세요"),
            client.asimple_chat("반갑습니다"),
            client.asimple_chat("좋은 하루 되세요")
        ]
        
        responses = await asyncio.gather(*tasks)
        
        assert len(responses) == 3
        assert all(isinstance(r, str) for r in responses)
        assert all(len(r) > 0 for r in responses)


@pytest.mark.asyncio
async def test_async_error_handling():
    """Test async error handling."""
    async with HyperClovaX() as client:
        # Test invalid model
        with pytest.raises(Exception):
            await client.achat_completion(
                model="invalid-model",
                messages=[{"role": "user", "content": "test"}]
            )
        
        # Test HCX-007 with wrong parameter
        from hyperclovax.exceptions import ValidationError
        with pytest.raises(ValidationError):
            await client.achat_completion(
                model="HCX-007",
                messages=[{"role": "user", "content": "test"}],
                max_tokens=100  # Should use max_completion_tokens
            )