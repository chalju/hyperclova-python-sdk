"""Debug and logging utilities for HyperClovaX SDK.

This module provides easy-to-use debugging and logging capabilities designed
specifically for junior developers learning to use the HyperClovaX SDK.

Features:
- Simple debug logging with automatic formatting
- Request/response logging for API calls
- Token usage tracking and warnings
- Performance monitoring with timing
- Error context with helpful suggestions

Examples:
    Basic debug logging:
    >>> from hyperclovax.debug import DebugLogger
    >>> debug = DebugLogger(level="INFO")
    >>> debug.info("Starting chat completion")
    
    Request/response debugging:
    >>> debug.log_request("POST", "/chat/completions", {"model": "hcx-005"})
    >>> debug.log_response(200, {"message": "success"})
    
    Token usage monitoring:
    >>> debug.track_tokens(1500, warning_threshold=2000)
    >>> debug.show_token_summary()
"""

import json
import time
import logging
import sys
from typing import Any, Dict, Optional, Union, List
from datetime import datetime
from contextlib import contextmanager

# Configure logging format for better readability
LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class DebugLogger:
    """
    A beginner-friendly debug logger for HyperClovaX SDK operations.
    
    This class provides structured logging with automatic formatting,
    token tracking, performance monitoring, and helpful debugging information.
    
    Attributes:
        logger: Python logger instance
        token_count: Current token usage count
        request_count: Number of API requests made
        timing_stack: Stack for nested timing operations
        
    Examples:
        >>> # Basic usage
        >>> debug = DebugLogger()
        >>> debug.info("Application started")
        
        >>> # With custom settings
        >>> debug = DebugLogger(level="DEBUG", enable_file_logging=True)
        >>> debug.debug("Detailed debug information")
        
        >>> # Request/response logging
        >>> debug.log_request("POST", "/chat/completions", {"model": "hcx-005"})
        >>> debug.log_response(200, {"choices": [{"message": {"content": "Hello!"}}]})
    """
    
    def __init__(
        self,
        name: str = "hyperclovax",
        level: str = "INFO",
        enable_file_logging: bool = False,
        log_file: str = "hyperclovax_debug.log",
        show_timestamps: bool = True,
        track_tokens: bool = True
    ):
        """
        Initialize the debug logger.
        
        Args:
            name: Logger name (appears in log messages)
            level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            enable_file_logging: Whether to save logs to a file
            log_file: Path to log file (if file logging enabled)
            show_timestamps: Whether to show timestamps in console output
            track_tokens: Whether to track token usage automatically
            
        Examples:
            >>> # Basic logger
            >>> debug = DebugLogger()
            
            >>> # Debug level with file logging
            >>> debug = DebugLogger(level="DEBUG", enable_file_logging=True)
            
            >>> # Custom configuration
            >>> debug = DebugLogger(
            ...     name="my_app",
            ...     level="WARNING", 
            ...     log_file="my_debug.log"
            ... )
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Clear existing handlers to avoid duplicates
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        if show_timestamps:
            console_formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
        else:
            console_formatter = logging.Formatter("%(name)s | %(levelname)s | %(message)s")
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (optional)
        if enable_file_logging:
            file_handler = logging.FileHandler(log_file)
            file_formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
        
        # Tracking variables
        self.track_tokens = track_tokens
        self.token_count = 0
        self.request_count = 0
        self.timing_stack: List[Dict[str, Any]] = []
        self.performance_data: List[Dict[str, Any]] = []
        
        # Token usage warnings
        self.token_warning_threshold = 5000
        self.token_error_threshold = 10000
        
        self.info(f"DebugLogger initialized (level: {level})")
    
    def debug(self, message: str, **kwargs):
        """Log a debug message with optional context."""
        self._log_with_context(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log an info message with optional context."""
        self._log_with_context(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log a warning message with optional context."""
        self._log_with_context(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log an error message with optional context."""
        self._log_with_context(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log a critical message with optional context."""
        self._log_with_context(logging.CRITICAL, message, **kwargs)
    
    def _log_with_context(self, level: int, message: str, **kwargs):
        """Internal method to log messages with additional context."""
        if kwargs:
            context_str = " | " + " | ".join(f"{k}={v}" for k, v in kwargs.items())
            message += context_str
        self.logger.log(level, message)
    
    def log_request(
        self, 
        method: str, 
        endpoint: str, 
        data: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None
    ):
        """
        Log an API request with formatted details.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            data: Request payload
            headers: Request headers (sensitive data will be masked)
            
        Examples:
            >>> debug.log_request("POST", "/chat/completions", {
            ...     "model": "hcx-005",
            ...     "messages": [{"role": "user", "content": "Hello"}]
            ... })
        """
        self.request_count += 1
        
        # Mask sensitive headers
        safe_headers = {}
        if headers:
            for key, value in headers.items():
                if key.lower() in ['authorization', 'api-key']:
                    safe_headers[key] = f"{value[:10]}..." if len(value) > 10 else "***"
                else:
                    safe_headers[key] = value
        
        self.info(
            f"API Request #{self.request_count}",
            method=method,
            endpoint=endpoint
        )
        
        if data:
            # Estimate tokens from request data
            if self.track_tokens:
                estimated_tokens = self._estimate_tokens(data)
                self.add_tokens(estimated_tokens, "request")
            
            # Log formatted request data
            self.debug(f"Request data: {self._format_json(data)}")
        
        if safe_headers:
            self.debug(f"Headers: {self._format_json(safe_headers)}")
    
    def log_response(
        self, 
        status_code: int, 
        data: Optional[Dict[str, Any]] = None,
        duration: Optional[float] = None
    ):
        """
        Log an API response with formatted details.
        
        Args:
            status_code: HTTP status code
            data: Response payload
            duration: Request duration in seconds
            
        Examples:
            >>> debug.log_response(200, {
            ...     "choices": [{"message": {"content": "Hello there!"}}],
            ...     "usage": {"total_tokens": 15}
            ... }, duration=1.23)
        """
        status_emoji = "✅" if status_code < 400 else "❌"
        
        log_args = {
            "status": status_code,
            "emoji": status_emoji
        }
        
        if duration:
            log_args["duration"] = f"{duration:.2f}s"
        
        self.info(f"API Response #{self.request_count}", **log_args)
        
        if data:
            # Track token usage from response
            if self.track_tokens and 'usage' in data:
                usage = data['usage']
                if 'total_tokens' in usage:
                    self.add_tokens(usage['total_tokens'], "response")
                elif 'totalTokens' in usage:
                    self.add_tokens(usage['totalTokens'], "response")
            
            # Log formatted response data
            self.debug(f"Response data: {self._format_json(data)}")
    
    def add_tokens(self, count: int, source: str = "manual"):
        """
        Add to token usage tracking with automatic warnings.
        
        Args:
            count: Number of tokens to add
            source: Source of token usage (request, response, manual)
            
        Examples:
            >>> debug.add_tokens(1500, "chat_completion")
            >>> debug.add_tokens(250, "embedding")
        """
        if not self.track_tokens:
            return
        
        self.token_count += count
        
        self.debug(f"Token usage", 
                  added=count, 
                  source=source, 
                  total=self.token_count)
        
        # Check for warnings
        if self.token_count > self.token_error_threshold:
            self.error(f"⚠️  High token usage: {self.token_count} tokens! "
                      "Consider reviewing your requests to avoid unexpected costs.")
        elif self.token_count > self.token_warning_threshold:
            self.warning(f"Token usage is getting high: {self.token_count} tokens. "
                        "Monitor your usage to control costs.")
    
    def reset_token_count(self):
        """Reset token counter to zero."""
        old_count = self.token_count
        self.token_count = 0
        self.info(f"Token counter reset (was: {old_count})")
    
    def show_token_summary(self):
        """Display a summary of current token usage."""
        if not self.track_tokens:
            self.info("Token tracking is disabled")
            return
        
        summary = [
            f"📊 Token Usage Summary",
            f"   Current total: {self.token_count} tokens",
            f"   API requests: {self.request_count}",
            f"   Average per request: {self.token_count // max(1, self.request_count)} tokens"
        ]
        
        if self.token_count > 0:
            estimated_cost = self.token_count * 0.0001  # Rough estimate
            summary.append(f"   Estimated cost: ~${estimated_cost:.4f}")
        
        # Warning levels
        if self.token_count > self.token_error_threshold:
            summary.append(f"   ⚠️  Status: HIGH USAGE - Monitor closely!")
        elif self.token_count > self.token_warning_threshold:
            summary.append(f"   ⚠️  Status: Moderate usage - Keep watching")
        else:
            summary.append(f"   ✅ Status: Normal usage")
        
        for line in summary:
            self.info(line)
    
    @contextmanager
    def timer(self, operation_name: str):
        """
        Context manager for timing operations with automatic logging.
        
        Args:
            operation_name: Name of the operation being timed
            
        Examples:
            >>> with debug.timer("chat_completion"):
            ...     response = client.chat_completion(...)
            
            >>> with debug.timer("embedding_batch"):
            ...     embeddings = [client.embedding(text) for text in texts]
        """
        start_time = time.time()
        self.timing_stack.append({
            "name": operation_name,
            "start": start_time
        })
        
        self.debug(f"⏱️  Started timing: {operation_name}")
        
        try:
            yield
        finally:
            end_time = time.time()
            duration = end_time - start_time
            
            # Remove from stack
            if self.timing_stack and self.timing_stack[-1]["name"] == operation_name:
                self.timing_stack.pop()
            
            # Log timing result
            self.info(f"⏱️  Completed: {operation_name}", duration=f"{duration:.2f}s")
            
            # Store performance data
            self.performance_data.append({
                "operation": operation_name,
                "duration": duration,
                "timestamp": datetime.now().isoformat()
            })
    
    def show_performance_summary(self):
        """Display a summary of operation performance."""
        if not self.performance_data:
            self.info("No performance data available")
            return
        
        # Calculate statistics
        durations = [d["duration"] for d in self.performance_data]
        avg_duration = sum(durations) / len(durations)
        max_duration = max(durations)
        min_duration = min(durations)
        
        summary = [
            f"⚡ Performance Summary",
            f"   Operations tracked: {len(self.performance_data)}",
            f"   Average duration: {avg_duration:.2f}s",
            f"   Fastest: {min_duration:.2f}s",
            f"   Slowest: {max_duration:.2f}s"
        ]
        
        # Show slowest operations
        sorted_ops = sorted(self.performance_data, key=lambda x: x["duration"], reverse=True)
        if len(sorted_ops) > 0:
            summary.append(f"   Slowest operations:")
            for i, op in enumerate(sorted_ops[:3]):
                summary.append(f"     {i+1}. {op['operation']}: {op['duration']:.2f}s")
        
        for line in summary:
            self.info(line)
    
    def log_error_with_suggestions(
        self, 
        error: Exception, 
        context: str = "",
        suggestions: Optional[List[str]] = None
    ):
        """
        Log an error with helpful suggestions for junior developers.
        
        Args:
            error: The exception that occurred
            context: Additional context about what was happening
            suggestions: List of helpful suggestions for fixing the error
            
        Examples:
            >>> try:
            ...     response = client.chat_completion(model="invalid-model", messages=[])
            ... except Exception as e:
            ...     debug.log_error_with_suggestions(
            ...         e, 
            ...         "chat completion request",
            ...         ["Check if model name is correct", "Verify API key is valid"]
            ...     )
        """
        error_type = type(error).__name__
        error_msg = str(error)
        
        self.error(f"❌ {error_type} occurred", context=context)
        self.error(f"   Error: {error_msg}")
        
        if suggestions:
            self.info("💡 Suggestions to fix this error:")
            for i, suggestion in enumerate(suggestions, 1):
                self.info(f"   {i}. {suggestion}")
    
    def _estimate_tokens(self, data: Dict[str, Any]) -> int:
        """Rough estimation of token count from request data."""
        text_content = ""
        
        # Extract text from various places in the request
        if "messages" in data:
            for msg in data["messages"]:
                if isinstance(msg.get("content"), str):
                    text_content += msg["content"] + " "
                elif isinstance(msg.get("content"), list):
                    for content in msg["content"]:
                        if isinstance(content, dict) and content.get("type") == "text":
                            text_content += content.get("text", "") + " "
        
        if "text" in data:
            text_content += str(data["text"])
        
        # Rough estimation: ~4 characters per token
        return max(len(text_content) // 4, 1)
    
    def _format_json(self, data: Any, indent: int = 2) -> str:
        """Format JSON data for logging with truncation for large objects."""
        try:
            json_str = json.dumps(data, indent=indent, ensure_ascii=False)
            
            # Truncate very large JSON for readability
            if len(json_str) > 1000:
                lines = json_str.split('\n')
                if len(lines) > 20:
                    truncated = '\n'.join(lines[:10]) + '\n  ... (truncated) ...\n' + '\n'.join(lines[-5:])
                    return truncated
            
            return json_str
        except (TypeError, ValueError):
            return str(data)


# Convenience function for quick debugging
def create_debug_logger(
    level: str = "INFO",
    enable_file_logging: bool = False
) -> DebugLogger:
    """
    Create a debug logger with sensible defaults.
    
    This is a convenience function for quickly setting up debugging.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        enable_file_logging: Whether to also log to a file
        
    Returns:
        DebugLogger instance ready to use
        
    Examples:
        >>> # Quick setup for development
        >>> debug = create_debug_logger("DEBUG")
        >>> debug.info("Ready to debug!")
        
        >>> # Production logging with file output
        >>> debug = create_debug_logger("WARNING", enable_file_logging=True)
    """
    return DebugLogger(level=level, enable_file_logging=enable_file_logging)


# Global debug instance for simple usage
_global_debug_logger: Optional[DebugLogger] = None


def enable_debug(level: str = "INFO", enable_file_logging: bool = False):
    """
    Enable global debug logging for the entire SDK.
    
    This creates a global logger that can be used throughout your application
    without needing to pass around logger instances.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        enable_file_logging: Whether to also log to a file
        
    Examples:
        >>> from hyperclovax.debug import enable_debug
        >>> enable_debug("DEBUG")  # Now all SDK operations will be logged
        
        >>> # Or for production with file logging
        >>> enable_debug("WARNING", enable_file_logging=True)
    """
    global _global_debug_logger
    _global_debug_logger = DebugLogger(
        name="hyperclovax_global",
        level=level, 
        enable_file_logging=enable_file_logging
    )
    _global_debug_logger.info("Global debug logging enabled")


def get_debug_logger() -> Optional[DebugLogger]:
    """
    Get the global debug logger if it exists.
    
    Returns:
        Global DebugLogger instance or None if not enabled
        
    Examples:
        >>> from hyperclovax.debug import enable_debug, get_debug_logger
        >>> enable_debug("INFO")
        >>> debug = get_debug_logger()
        >>> if debug:
        ...     debug.info("Using global logger")
    """
    return _global_debug_logger


def disable_debug():
    """
    Disable global debug logging.
    
    Examples:
        >>> from hyperclovax.debug import disable_debug
        >>> disable_debug()  # Stop all global logging
    """
    global _global_debug_logger
    if _global_debug_logger:
        _global_debug_logger.info("Global debug logging disabled")
        _global_debug_logger = None