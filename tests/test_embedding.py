"""Tests for Embedding v2 API."""

import pytest
import numpy as np
from hyperclovax import HyperClovaX


class TestEmbedding:
    """Test embedding functionality."""
    
    def test_basic_embedding(self, client):
        """Test basic text embedding."""
        text = "Hello, world!"
        
        response = client.embedding(text)
        
        assert response.embedding
        assert len(response.embedding) == 1024  # Should be 1024-dimensional
        assert response.input_tokens > 0
        assert all(isinstance(x, float) for x in response.embedding)
    
    def test_korean_text_embedding(self, client):
        """Test embedding with Korean text."""
        text = "안녕하세요, 반갑습니다."
        
        response = client.embedding(text)
        
        assert response.embedding
        assert len(response.embedding) == 1024
        assert response.input_tokens > 0
    
    def test_long_text_embedding(self, client):
        """Test embedding with longer text."""
        text = """
        Artificial intelligence (AI) is intelligence demonstrated by machines,
        in contrast to the natural intelligence displayed by humans and animals.
        Leading AI textbooks define the field as the study of intelligent agents.
        """
        
        response = client.embedding(text)
        
        assert response.embedding
        assert len(response.embedding) == 1024
        assert response.input_tokens > 0
    
    def test_embedding_similarity(self, client):
        """Test that similar texts have similar embeddings."""
        text1 = "The cat is sleeping on the sofa."
        text2 = "A cat is resting on the couch."
        text3 = "The weather is nice today."
        
        embedding1 = client.embedding(text1).embedding
        embedding2 = client.embedding(text2).embedding
        embedding3 = client.embedding(text3).embedding
        
        # Convert to numpy arrays for cosine similarity
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        vec3 = np.array(embedding3)
        
        # Calculate cosine similarities
        def cosine_similarity(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        
        sim_12 = cosine_similarity(vec1, vec2)  # Similar texts
        sim_13 = cosine_similarity(vec1, vec3)  # Different texts
        
        # Similar texts should have higher similarity
        assert sim_12 > sim_13
    
    def test_empty_text_handling(self, client):
        """Test handling of empty or very short text."""
        # API actually accepts empty strings and returns embedding with 0 tokens
        response = client.embedding("")
        assert response.embedding  # Should return a valid embedding
        assert len(response.embedding) == 1024
        assert response.input_tokens == 0  # Empty string should have 0 tokens
    
    def test_special_characters(self, client):
        """Test embedding with special characters."""
        text = "Test with special chars: !@#$%^&*()_+-=[]{}|;:',.<>?/~`"
        
        response = client.embedding(text)
        
        assert response.embedding
        assert len(response.embedding) == 1024
        assert response.input_tokens > 0
    
    def test_mixed_language_embedding(self, client):
        """Test embedding with mixed languages."""
        text = "Hello 안녕하세요 Bonjour こんにちは"
        
        response = client.embedding(text)
        
        assert response.embedding
        assert len(response.embedding) == 1024
        assert response.input_tokens > 0
    
    def test_embedding_normalization(self, client):
        """Test if embeddings have reasonable norm."""
        text = "Test normalization"
        
        response = client.embedding(text)
        embedding = np.array(response.embedding)
        
        # Check that the vector has a reasonable norm
        norm = np.linalg.norm(embedding)
        # HyperClovaX embeddings are not normalized to unit length
        # Just check that norm is non-zero and reasonable
        assert norm > 0.1 and norm < 100.0
    
    def test_token_count(self, client):
        """Test that token count increases with text length."""
        short_text = "Hello"
        long_text = "Hello " * 100
        
        short_response = client.embedding(short_text)
        long_response = client.embedding(long_text)
        
        assert long_response.input_tokens > short_response.input_tokens
    
    def test_max_length_text(self, client):
        """Test with text near max character limit."""
        # Create a long text (but within 8192 character limit)
        long_text = "This is a test sentence. " * 300  # ~7500 characters
        
        response = client.embedding(long_text)
        
        assert response.embedding
        assert len(response.embedding) == 1024
        assert response.input_tokens > 0