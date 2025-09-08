"""Tests for HCX-007 (Thinking) model."""

import pytest
from hyperclovax import HyperClovaX, Model, ThinkingEffort, Message, Role


class TestHCX007:
    """Test HCX-007 model features."""
    
    def test_basic_chat_completion(self, client):
        """Test basic chat completion without thinking."""
        messages = [
            Message(role=Role.SYSTEM, content="You are a helpful assistant."),
            Message(role=Role.USER, content="What is 2 + 2?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            max_completion_tokens=100,
            thinking_effort=ThinkingEffort.NONE,
            temperature=0.1
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert "4" in response.message.content
        assert response.usage.completion_tokens > 0
    
    def test_thinking_low(self, client):
        """Test with low thinking effort."""
        messages = [
            Message(role=Role.USER, content="Explain why the sky is blue in simple terms.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            max_completion_tokens=5120,
            thinking_effort=ThinkingEffort.LOW,
            temperature=0.3
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        if hasattr(response.message, 'thinking_content'):
            assert response.message.thinking_content
        assert response.usage.completion_tokens > 0
    
    def test_thinking_medium(self, client):
        """Test with medium thinking effort."""
        messages = [
            Message(
                role=Role.USER,
                content="A farmer has 17 sheep. All but 9 die. How many are left?"
            )
        ]
        
        response = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            max_completion_tokens=10240,
            thinking_effort=ThinkingEffort.MEDIUM,
            temperature=0.2
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert "9" in response.message.content.lower()
        if hasattr(response.message, 'thinking_content'):
            assert response.message.thinking_content
    
    def test_thinking_high(self, client):
        """Test with high thinking effort."""
        messages = [
            Message(
                role=Role.USER,
                content="Prove that the sum of angles in a triangle is 180 degrees."
            )
        ]
        
        response = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            max_completion_tokens=20480,
            thinking_effort=ThinkingEffort.HIGH,
            temperature=0.1
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert "180" in response.message.content
        if hasattr(response.message, 'thinking_content'):
            assert response.message.thinking_content
            # High effort should produce longer thinking
            assert len(response.message.thinking_content) > 100
    
    def test_custom_parameters(self, client):
        """Test with custom generation parameters."""
        messages = [
            Message(role=Role.USER, content="Write a haiku about programming.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            max_completion_tokens=200,
            thinking_effort=ThinkingEffort.NONE,
            temperature=0.8,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.2,
            seed=42
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert response.seed == 42
    
    def test_multi_turn_conversation(self, client):
        """Test multi-turn conversation."""
        messages = [
            Message(role=Role.SYSTEM, content="You are a math tutor."),
            Message(role=Role.USER, content="What is a prime number?"),
            Message(
                role=Role.ASSISTANT,
                content="A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself."
            ),
            Message(role=Role.USER, content="Give me an example of a prime number.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            max_completion_tokens=100,
            thinking_effort=ThinkingEffort.NONE,
            temperature=0.3
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        # Should mention a prime number like 2, 3, 5, 7, etc.
        assert any(str(n) in response.message.content for n in [2, 3, 5, 7, 11, 13])
    
    def test_streaming(self, client):
        """Test streaming response."""
        messages = [
            Message(role=Role.USER, content="Count from 1 to 5.")
        ]
        
        stream = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            max_completion_tokens=100,
            thinking_effort=ThinkingEffort.NONE,
            temperature=0.1,
            stream=True
        )
        
        collected_content = []
        collected_thinking = []
        
        for chunk in stream:
            if "message" in chunk and chunk["message"]:
                message = chunk["message"]
                
                # Collect regular content
                if message.get("content"):
                    collected_content.append(message["content"])
                
                # Collect thinking content (may be used even with NONE effort)
                if message.get("thinkingContent"):
                    collected_thinking.append(message["thinkingContent"])
        
        full_content = "".join(collected_content)
        full_thinking = "".join(collected_thinking)
        
        # Either content or thinking content should contain the numbers
        combined_content = full_content + full_thinking
        assert combined_content, "No content was received from streaming response"
        assert any(str(n) in combined_content for n in [1, 2, 3, 4, 5]), f"Numbers not found in content: '{combined_content}'"