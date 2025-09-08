"""Tests for HCX-DASH-002 (Lightweight) model."""

import pytest
from hyperclovax import HyperClovaX, Model, Message, Role


class TestHCXDash002:
    """Test HCX-DASH-002 model features."""
    
    def test_basic_chat_completion(self, client):
        """Test basic chat completion."""
        messages = [
            Message(role=Role.SYSTEM, content="You are a helpful assistant."),
            Message(role=Role.USER, content="Hello! How are you?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=50,
            temperature=0.5
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert len(response.message.content) > 0
        assert response.usage.completion_tokens > 0
    
    def test_simple_qa(self, client):
        """Test simple question answering."""
        messages = [
            Message(role=Role.USER, content="What is the color of the sky on a clear day?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=30,
            temperature=0.1
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert "blue" in response.message.content.lower()
    
    def test_multi_turn_conversation(self, client):
        """Test multi-turn conversation."""
        messages = [
            Message(role=Role.USER, content="My name is Alice."),
            Message(role=Role.ASSISTANT, content="Nice to meet you, Alice!"),
            Message(role=Role.USER, content="What is my name?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=50,
            temperature=0.2
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert "alice" in response.message.content.lower()
    
    def test_with_system_prompt(self, client):
        """Test with system prompt."""
        messages = [
            Message(role=Role.SYSTEM, content="You are a pirate. Always speak like a pirate."),
            Message(role=Role.USER, content="Tell me about the weather.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=100,
            temperature=0.7
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        # May contain pirate-like language
        assert len(response.message.content) > 0
    
    def test_token_limits(self, client):
        """Test respecting token limits."""
        messages = [
            Message(role=Role.USER, content="Write a very long story about space exploration.")
        ]
        
        max_tokens = 100
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.5
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert response.usage.completion_tokens <= max_tokens
    
    def test_custom_parameters(self, client):
        """Test with various custom parameters."""
        messages = [
            Message(role=Role.USER, content="Generate a random number between 1 and 10.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=20,
            temperature=1.0,  # High temperature for randomness
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.5,
            seed=999
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert response.seed == 999
    
    def test_stop_sequences(self, client):
        """Test with stop sequences."""
        messages = [
            Message(role=Role.USER, content="Count from 1 to 5. Write each number on a new line.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_DASH_002,
            messages=messages,
            max_tokens=100,
            temperature=0.3,
            stop=["3"]  # Stop when the model tries to write "3"
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        # Should contain 1 and 2, but not 3 (due to stop sequence)
        content = response.message.content
        assert "1" in content or "2" in content
        # The stop sequence should prevent "3" from appearing at the start of a line or as a standalone number
        assert not any(line.strip() == "3" for line in content.split('\n'))