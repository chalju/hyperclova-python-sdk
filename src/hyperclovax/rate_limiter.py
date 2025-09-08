"""Rate limiter implementation for HyperClovaX SDK."""

import time
import threading
from typing import Dict, Optional
from dataclasses import dataclass, field

from .exceptions import RateLimitError


@dataclass
class RateLimitBucket:
    """Token bucket for rate limiting."""
    capacity: float  # Max tokens
    tokens: float  # Current tokens
    refill_rate: float  # Tokens per second
    last_refill: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _refill(self):
        """Refill tokens based on elapsed time."""
        now = time.time()
        elapsed = now - self.last_refill
        tokens_to_add = elapsed * self.refill_rate
        self.tokens = min(self.capacity, self.tokens + tokens_to_add)
        self.last_refill = now

    def consume(self, tokens: float = 1.0) -> bool:
        """
        Try to consume tokens from the bucket.
        
        Args:
            tokens: Number of tokens to consume
            
        Returns:
            True if tokens were consumed, False otherwise
        """
        with self.lock:
            self._refill()
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

    def wait_time(self, tokens: float = 1.0) -> float:
        """
        Calculate wait time for tokens to be available.
        
        Args:
            tokens: Number of tokens needed
            
        Returns:
            Seconds to wait (0 if tokens available)
        """
        with self.lock:
            self._refill()
            if self.tokens >= tokens:
                return 0.0
            needed = tokens - self.tokens
            return needed / self.refill_rate


class RateLimiter:
    """Rate limiter for API requests."""

    def __init__(self):
        self._buckets: Dict[str, Dict[str, RateLimitBucket]] = {}
        self._lock = threading.Lock()

    def _get_bucket(self, model: str, limit_type: str) -> Optional[RateLimitBucket]:
        """Get or create a rate limit bucket."""
        with self._lock:
            if model not in self._buckets:
                self._buckets[model] = {}
            
            if limit_type not in self._buckets[model]:
                # Create bucket based on model and type
                if limit_type == "qpm":
                    capacity, refill_rate = self._get_qpm_config(model)
                elif limit_type == "tpm":
                    capacity, refill_rate = self._get_tpm_config(model)
                else:
                    return None
                
                self._buckets[model][limit_type] = RateLimitBucket(
                    capacity=capacity,
                    tokens=capacity,
                    refill_rate=refill_rate
                )
            
            return self._buckets[model][limit_type]

    def _get_qpm_config(self, model: str) -> tuple[float, float]:
        """Get QPM configuration for model."""
        from .constants import MODEL_CONFIGS, EMBEDDING_CONFIG, Model
        
        # Handle embedding separately
        if model == "embedding":
            qpm = EMBEDDING_CONFIG["qpm"]
            return float(qpm), qpm / 60.0
        
        # Handle LLM models
        try:
            model_enum = Model(model)
            config = MODEL_CONFIGS[model_enum]
            qpm = config["qpm"]
            return float(qpm), qpm / 60.0
        except (KeyError, ValueError):
            # Default conservative limits
            return 60.0, 1.0

    def _get_tpm_config(self, model: str) -> tuple[float, float]:
        """Get TPM configuration for model."""
        from .constants import MODEL_CONFIGS, EMBEDDING_CONFIG, Model
        
        # Handle embedding separately
        if model == "embedding":
            tpm = EMBEDDING_CONFIG["tpm"]
            return float(tpm), tpm / 60.0
        
        # Handle LLM models
        try:
            model_enum = Model(model)
            config = MODEL_CONFIGS[model_enum]
            tpm = config["tpm"]
            return float(tpm), tpm / 60.0
        except (KeyError, ValueError):
            # Default conservative limits
            return 60000.0, 1000.0

    def check_and_consume(self, model: str, tokens: int = 0) -> None:
        """
        Check rate limits and consume tokens if available.
        
        Args:
            model: Model name
            tokens: Number of tokens to consume (for TPM)
            
        Raises:
            RateLimitError: If rate limit would be exceeded
        """
        # Check QPM (1 request)
        qpm_bucket = self._get_bucket(model, "qpm")
        if qpm_bucket and not qpm_bucket.consume(1.0):
            wait_time = qpm_bucket.wait_time(1.0)
            raise RateLimitError(model, "QPM", wait_time)
        
        # Check TPM if tokens specified
        if tokens > 0:
            tpm_bucket = self._get_bucket(model, "tpm")
            if tpm_bucket and not tpm_bucket.consume(float(tokens)):
                # Restore QPM token since TPM failed
                if qpm_bucket:
                    with qpm_bucket.lock:
                        qpm_bucket.tokens += 1.0
                
                wait_time = tpm_bucket.wait_time(float(tokens))
                raise RateLimitError(model, "TPM", wait_time)

    def wait_if_needed(self, model: str, tokens: int = 0) -> None:
        """
        Wait if necessary to respect rate limits.
        
        Args:
            model: Model name
            tokens: Number of tokens to consume (for TPM)
        """
        while True:
            try:
                self.check_and_consume(model, tokens)
                break
            except RateLimitError as e:
                if e.retry_after:
                    time.sleep(e.retry_after)
                else:
                    time.sleep(1.0)