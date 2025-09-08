"""
Utility functions for HyperClovaX SDK.
"""

from typing import Optional, Union, List, Dict, Any
import tiktoken
import re


class TokenCounter:
    """
    Token counting utility for HyperClovaX models.
    
    Uses tiktoken for accurate token counting, falling back to
    character-based estimation when needed.
    """
    
    # Token to character ratios for different languages
    # Based on empirical analysis of various texts
    TOKEN_TO_CHAR_RATIOS = {
        'english': 4.0,      # ~4 characters per token
        'korean': 2.5,       # ~2.5 characters per token (한글)
        'chinese': 1.5,      # ~1.5 characters per token (中文)
        'japanese': 2.0,     # ~2 characters per token (日本語)
        'mixed': 3.0,        # Default for mixed content
    }
    
    # Model-specific token limits
    MODEL_TOKEN_LIMITS = {
        'hcx-007': {
            'max_input_tokens': 128000,
            'max_output_tokens': 16384,
            'max_thinking_tokens': 64000,
        },
        'hcx-005': {
            'max_input_tokens': 8192,
            'max_output_tokens': 4096,
        },
        'hcx-dash-002': {
            'max_input_tokens': 256000,
            'max_output_tokens': 16384,
        },
        'embedding': {
            'max_input_tokens': 8192,  # ~32K characters
        }
    }
    
    def __init__(self, model: str = "hcx-007"):
        """
        Initialize token counter for specific model.
        
        Args:
            model: Model name (hcx-007, hcx-005, hcx-dash-002, embedding)
        """
        self.model = model.lower()
        self.encoding = None
        
        # Try to initialize tiktoken encoding
        try:
            # Use cl100k_base encoding (GPT-4 compatible)
            self.encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Fallback to character-based estimation
            pass
    
    def count_tokens(self, text: str, language: str = 'mixed') -> int:
        """
        Count tokens in text.
        
        Args:
            text: Text to count tokens for
            language: Language hint for better estimation (english, korean, chinese, japanese, mixed)
            
        Returns:
            Estimated number of tokens
        """
        if not text:
            return 0
        
        # Try tiktoken first
        if self.encoding:
            try:
                return len(self.encoding.encode(text))
            except Exception:
                pass
        
        # Fallback to character-based estimation
        return self._estimate_tokens(text, language)
    
    def _estimate_tokens(self, text: str, language: str = 'mixed') -> int:
        """
        Estimate tokens based on character count and language.
        
        Args:
            text: Text to estimate tokens for
            language: Language hint
            
        Returns:
            Estimated number of tokens
        """
        # Detect language if not specified
        if language == 'mixed':
            language = self._detect_language(text)
        
        char_count = len(text)
        ratio = self.TOKEN_TO_CHAR_RATIOS.get(language, 3.0)
        
        # Estimate tokens (round up for safety)
        estimated_tokens = int(char_count / ratio) + 1
        
        return estimated_tokens
    
    def _detect_language(self, text: str) -> str:
        """
        Simple language detection based on character ranges.
        
        Args:
            text: Text to detect language for
            
        Returns:
            Detected language (english, korean, chinese, japanese, mixed)
        """
        # Count characters by type
        korean = len(re.findall(r'[\u3130-\u318F\uAC00-\uD7AF]', text))
        chinese = len(re.findall(r'[\u4E00-\u9FFF]', text))
        japanese = len(re.findall(r'[\u3040-\u309F\u30A0-\u30FF]', text))
        english = len(re.findall(r'[a-zA-Z]', text))
        
        total = len(text)
        if total == 0:
            return 'mixed'
        
        # Determine dominant language
        if korean / total > 0.3:
            return 'korean'
        elif chinese / total > 0.3:
            return 'chinese'
        elif japanese / total > 0.3:
            return 'japanese'
        elif english / total > 0.5:
            return 'english'
        else:
            return 'mixed'
    
    def validate_token_limit(
        self, 
        text: str, 
        limit_type: str = 'input',
        language: str = 'mixed'
    ) -> tuple[bool, int, int]:
        """
        Validate if text is within token limits.
        
        Args:
            text: Text to validate
            limit_type: Type of limit ('input', 'output', 'thinking', 'embedding')
            language: Language hint for token counting
            
        Returns:
            Tuple of (is_valid, token_count, limit)
        """
        token_count = self.count_tokens(text, language)
        
        # Get appropriate limit
        model_limits = self.MODEL_TOKEN_LIMITS.get(self.model, {})
        
        if self.model == 'embedding':
            # For embedding model, always use max_input_tokens
            limit = model_limits.get('max_input_tokens', 8192)
        else:
            # For other models, use the specified limit type
            limit_key = f'max_{limit_type}_tokens'
            limit = model_limits.get(limit_key, 8192)  # Default to 8192
        
        is_valid = token_count <= limit
        
        return is_valid, token_count, limit
    
    def get_max_characters(self, limit_type: str = 'input', language: str = 'mixed') -> int:
        """
        Get approximate maximum character count for token limit.
        
        Args:
            limit_type: Type of limit ('input', 'output', 'thinking', 'embedding')
            language: Language hint
            
        Returns:
            Approximate maximum character count
        """
        # Get token limit
        if self.model == 'embedding':
            token_limit = self.MODEL_TOKEN_LIMITS['embedding']['max_input_tokens']
        else:
            model_limits = self.MODEL_TOKEN_LIMITS.get(self.model, {})
            limit_key = f'max_{limit_type}_tokens'
            token_limit = model_limits.get(limit_key, 8192)
        
        # Convert to approximate character count
        ratio = self.TOKEN_TO_CHAR_RATIOS.get(language, 3.0)
        max_chars = int(token_limit * ratio)
        
        return max_chars


def count_tokens(text: str, model: str = "hcx-007", language: str = 'mixed') -> int:
    """
    Convenience function to count tokens in text.
    
    Args:
        text: Text to count tokens for
        model: Model name for context
        language: Language hint (english, korean, chinese, japanese, mixed)
        
    Returns:
        Estimated number of tokens
    """
    counter = TokenCounter(model)
    return counter.count_tokens(text, language)


def validate_embedding_input(text: str, language: str = 'mixed') -> tuple[bool, int, int]:
    """
    Validate embedding input text length.
    
    Args:
        text: Input text for embedding
        language: Language hint
        
    Returns:
        Tuple of (is_valid, token_count, limit)
    """
    counter = TokenCounter('embedding')
    return counter.validate_token_limit(text, 'input', language)


def estimate_completion_tokens(
    prompt: str,
    max_tokens: Optional[int] = None,
    model: str = "hcx-007",
    language: str = 'mixed'
) -> dict:
    """
    Estimate token usage for a completion request.
    
    Args:
        prompt: Input prompt
        max_tokens: Maximum completion tokens requested
        model: Model name
        language: Language hint
        
    Returns:
        Dictionary with token estimates
    """
    counter = TokenCounter(model)
    
    prompt_tokens = counter.count_tokens(prompt, language)
    
    # Get model limits
    model_lower = model.lower()
    model_limits = counter.MODEL_TOKEN_LIMITS.get(model_lower, {})
    
    # Handle models that don't have output limits (like embedding)
    if model_lower == 'embedding':
        # Embedding model doesn't have output tokens
        return {
            'prompt_tokens': prompt_tokens,
            'max_completion_tokens': 0,
            'total_tokens': prompt_tokens,
            'within_limits': prompt_tokens <= model_limits.get('max_input_tokens', 8192)
        }
    
    # For chat models
    max_input = model_limits.get('max_input_tokens', 128000)
    max_output = model_limits.get('max_output_tokens', 16384)
    
    # Check if prompt exceeds input limit
    if prompt_tokens > max_input:
        return {
            'prompt_tokens': prompt_tokens,
            'max_completion_tokens': 0,
            'total_tokens': prompt_tokens,
            'within_limits': False
        }
    
    # Calculate available tokens for completion
    available_for_completion = min(max_output, max_input - prompt_tokens)
    
    # Use requested max_tokens or available tokens
    estimated_completion = min(max_tokens or available_for_completion, available_for_completion)
    
    return {
        'prompt_tokens': prompt_tokens,
        'max_completion_tokens': estimated_completion,
        'total_tokens': prompt_tokens + estimated_completion,
        'within_limits': prompt_tokens <= max_input and estimated_completion > 0
    }