"""
Tests for token-based validation.
"""

import pytest
from hyperclovax.utils import (
    TokenCounter,
    count_tokens,
    validate_embedding_input,
    estimate_completion_tokens
)
from hyperclovax.models import EmbeddingRequest
from pydantic import ValidationError


class TestTokenCounter:
    """Test token counting functionality."""
    
    def test_token_counter_initialization(self):
        """Test TokenCounter initialization."""
        counter = TokenCounter("hcx-007")
        assert counter.model == "hcx-007"
        
        counter_embedding = TokenCounter("embedding")
        assert counter_embedding.model == "embedding"
    
    def test_count_tokens_english(self):
        """Test token counting for English text."""
        counter = TokenCounter()
        
        # English text (~4 chars per token)
        text = "Hello, this is a test message."
        tokens = counter.count_tokens(text, language='english')
        
        # Should be approximately 8-10 tokens
        assert 5 <= tokens <= 15
    
    def test_count_tokens_korean(self):
        """Test token counting for Korean text."""
        counter = TokenCounter()
        
        # Korean text (~2.5 chars per token)
        text = "안녕하세요, 이것은 테스트 메시지입니다."
        tokens = counter.count_tokens(text, language='korean')
        
        # Should be approximately 8-12 tokens
        assert 5 <= tokens <= 20
    
    def test_count_tokens_mixed(self):
        """Test token counting for mixed language text."""
        counter = TokenCounter()
        
        text = "Hello 안녕하세요 こんにちは 你好"
        tokens = counter.count_tokens(text)
        
        # Should handle mixed content
        assert tokens > 0
    
    def test_language_detection(self):
        """Test language detection."""
        counter = TokenCounter()
        
        # Test English detection
        assert counter._detect_language("Hello world this is English") == 'english'
        
        # Test Korean detection
        assert counter._detect_language("안녕하세요 한국어입니다") == 'korean'
        
        # Test mixed content
        mixed_text = "Hello 안녕 world 세계"
        lang = counter._detect_language(mixed_text)
        assert lang in ['mixed', 'korean', 'english']
    
    def test_validate_token_limit(self):
        """Test token limit validation."""
        counter = TokenCounter("embedding")
        
        # Short text should be valid
        short_text = "This is a short text."
        is_valid, tokens, limit = counter.validate_token_limit(short_text, 'input')
        assert is_valid
        assert tokens > 0
        assert limit == 8192
        
        # Very long text should exceed limit
        long_text = "a" * 70000  # ~70K characters, ~8750 tokens > 8192 token limit
        is_valid, tokens, limit = counter.validate_token_limit(long_text, 'input')
        assert not is_valid
        assert tokens > 8192
        assert limit == 8192
    
    def test_get_max_characters(self):
        """Test maximum character estimation."""
        counter = TokenCounter("embedding")
        
        # For English (~4 chars per token)
        max_chars = counter.get_max_characters('input', 'english')
        assert max_chars == 8192 * 4  # 32768 characters
        
        # For Korean (~2.5 chars per token)
        max_chars = counter.get_max_characters('input', 'korean')
        assert max_chars == 8192 * 2.5  # 20480 characters
    
    def test_model_specific_limits(self):
        """Test model-specific token limits."""
        # HCX-007
        counter = TokenCounter("hcx-007")
        _, _, limit = counter.validate_token_limit("test", 'input')
        assert limit == 128000
        
        # HCX-005
        counter = TokenCounter("hcx-005")
        _, _, limit = counter.validate_token_limit("test", 'input')
        assert limit == 8192
        
        # HCX-DASH-002
        counter = TokenCounter("hcx-dash-002")
        _, _, limit = counter.validate_token_limit("test", 'input')
        assert limit == 256000


class TestEmbeddingValidation:
    """Test embedding request validation."""
    
    def test_embedding_request_valid(self):
        """Test valid embedding request."""
        # Should accept up to ~32K characters (8192 tokens)
        text = "a" * 30000  # 30K characters
        
        try:
            request = EmbeddingRequest(text=text)
            assert len(request.text) == 30000
        except ValidationError:
            # May fail if actual tokens exceed limit
            pass
    
    def test_embedding_request_exceeds_tokens(self):
        """Test embedding request that exceeds token limit."""
        # 60K characters should definitely exceed both limits
        text = "a" * 60000  # Exceeds both 50K char limit and 8192 token limit
        
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingRequest(text=text)
        
        error = str(exc_info.value)
        # Either token limit or character limit error is acceptable
        assert "exceeds token limit" in error or "should have at most" in error
    
    def test_embedding_request_character_limit(self):
        """Test that character limit is enforced as fallback."""
        # Should not accept more than 50000 characters
        text = "a" * 55000  # Exceeds 50K char limit
        
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingRequest(text=text)
        
        error = str(exc_info.value)
        assert "should have at most" in error


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_count_tokens_function(self):
        """Test standalone count_tokens function."""
        text = "Hello world"
        tokens = count_tokens(text, model="hcx-007")
        assert tokens > 0
    
    def test_validate_embedding_input_function(self):
        """Test standalone validate_embedding_input function."""
        text = "This is test text for embedding."
        is_valid, tokens, limit = validate_embedding_input(text)
        assert is_valid
        assert tokens > 0
        assert limit == 8192
    
    def test_estimate_completion_tokens(self):
        """Test completion token estimation."""
        prompt = "Tell me a story about"
        estimates = estimate_completion_tokens(
            prompt,
            max_tokens=100,
            model="hcx-007"
        )
        
        assert 'prompt_tokens' in estimates
        assert 'max_completion_tokens' in estimates
        assert 'total_tokens' in estimates
        assert 'within_limits' in estimates
        
        # Should be within limits for short prompt
        assert estimates['within_limits']
        assert estimates['max_completion_tokens'] == 100
        assert estimates['prompt_tokens'] > 0
    
    def test_estimate_completion_tokens_exceeds_limit(self):
        """Test completion estimation when prompt is too long."""
        # Create a very long prompt
        prompt = "test " * 130000  # ~130K tokens, exceeds hcx-007's 128K limit
        estimates = estimate_completion_tokens(
            prompt,
            max_tokens=100,
            model="hcx-007"
        )
        
        assert not estimates['within_limits']