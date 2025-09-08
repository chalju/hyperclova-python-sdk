"""
Custom exceptions for HyperClovaX SDK.

This module provides comprehensive error handling with helpful messages
and suggestions specifically designed to help junior developers understand
and resolve common issues when using the HyperClovaX SDK.

Each exception includes:
- Clear error descriptions
- Helpful suggestions for resolution  
- Links to documentation where applicable
- Examples of correct usage

Exception Hierarchy:
    HyperClovaXError (base)
    ├── APIError (HTTP and API response errors)
    ├── AuthenticationError (API key and auth issues)
    ├── RateLimitError (rate limiting and quota issues)
    ├── ValidationError (input validation failures)
    ├── ModelNotSupportedError (unsupported model features)
    ├── TokenLimitError (token count violations)
    └── ConfigurationError (client setup issues)
"""

from typing import List, Optional, Dict, Any


class HyperClovaXError(Exception):
    """
    Base exception for HyperClovaX SDK.
    
    All SDK exceptions inherit from this class, making it easy to catch
    any SDK-related error with a single except clause.
    
    Attributes:
        suggestions: List of helpful suggestions for resolving the error
        error_code: Optional error code for programmatic handling
        context: Additional context about when/where the error occurred
    
    Examples:
        >>> try:
        ...     client.chat_completion(...)
        ... except HyperClovaXError as e:
        ...     print(f"SDK Error: {e}")
        ...     if hasattr(e, 'suggestions'):
        ...         print("Suggestions:", e.suggestions)
    """
    
    def __init__(
        self, 
        message: str, 
        suggestions: Optional[List[str]] = None,
        error_code: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message)
        self.suggestions = suggestions or []
        self.error_code = error_code
        self.context = context or {}
    
    def get_help_message(self) -> str:
        """Get a formatted help message with suggestions."""
        help_msg = f"Error: {str(self)}"
        
        if self.suggestions:
            help_msg += "\n\nSuggestions to fix this:"
            for i, suggestion in enumerate(self.suggestions, 1):
                help_msg += f"\n  {i}. {suggestion}"
        
        if self.context:
            help_msg += f"\n\nContext: {self.context}"
        
        return help_msg


class APIError(HyperClovaXError):
    """
    API request failed with an HTTP error or API-specific error response.
    
    This error occurs when the API returns an error status code or
    when there are network-related issues with the request.
    
    Common causes:
    - Invalid API key or authentication issues (401, 403)
    - Rate limiting (429) 
    - Server errors (5xx)
    - Malformed requests (400)
    - Network connectivity issues
    
    Attributes:
        status_code: HTTP status code returned by the API
        api_code: API-specific error code (if available)
        retry_after: Suggested retry delay in seconds (for rate limits)
    """
    
    def __init__(
        self, 
        status_code: int, 
        message: str, 
        code: Optional[str] = None,
        retry_after: Optional[float] = None
    ):
        self.status_code = status_code
        self.api_code = code
        self.retry_after = retry_after
        
        # Generate helpful suggestions based on status code
        suggestions = self._get_suggestions_for_status(status_code)
        
        # Enhance error message with status code context
        enhanced_message = self._enhance_message(status_code, message)
        
        super().__init__(
            enhanced_message,
            suggestions=suggestions,
            error_code=code,
            context={
                "status_code": status_code,
                "retry_after": retry_after
            }
        )
    
    def _enhance_message(self, status_code: int, message: str) -> str:
        """Enhance the error message with status code context."""
        status_meanings = {
            400: "Bad Request - The request was malformed or invalid",
            401: "Unauthorized - Invalid or missing API key",
            403: "Forbidden - API key doesn't have required permissions",
            404: "Not Found - The requested endpoint doesn't exist",
            429: "Rate Limited - Too many requests sent",
            500: "Internal Server Error - Problem on the API server side",
            502: "Bad Gateway - API server is temporarily unavailable",
            503: "Service Unavailable - API is temporarily down for maintenance"
        }
        
        status_context = status_meanings.get(status_code, "HTTP Error")
        return f"{status_context} (HTTP {status_code}): {message}"
    
    def _get_suggestions_for_status(self, status_code: int) -> List[str]:
        """Get helpful suggestions based on HTTP status code."""
        suggestions_map = {
            400: [
                "Check that all required parameters are provided",
                "Verify that parameter values are in the correct format",
                "Ensure JSON payload is properly structured",
                "Check model name spelling and availability"
            ],
            401: [
                "Verify your API key is correct and not expired",
                "Check that HYPERCLOVAX_API_KEY environment variable is set",
                "Ensure API key has the 'Bearer ' prefix in headers",
                "Try regenerating your API key from the dashboard"
            ],
            403: [
                "Verify your API key has the required permissions",
                "Check if your account has access to the requested model",
                "Ensure you're not exceeding your account's usage limits",
                "Contact support if you believe this is an error"
            ],
            404: [
                "Check that the model name is spelled correctly",
                "Verify you're using a supported model (hcx-005, hcx-007, hcx-dash-002)",
                "Ensure the API endpoint URL is correct",
                "Check the SDK documentation for supported endpoints"
            ],
            429: [
                "Wait before retrying your request (use exponential backoff)",
                "Reduce the frequency of your API calls",
                "Consider upgrading your plan for higher rate limits",
                "Use the rate_limiter feature in the SDK to manage requests automatically"
            ],
            500: [
                "This is a temporary server error - try again in a few moments",
                "If the error persists, check the API status page",
                "Contact support if the issue continues",
                "Consider implementing retry logic with exponential backoff"
            ],
            502: [
                "API servers are temporarily unavailable - try again shortly",
                "Check the API status page for maintenance announcements",
                "Implement retry logic in your application",
                "Contact support if the issue persists for more than 15 minutes"
            ],
            503: [
                "API service is temporarily down for maintenance",
                "Check the API status page for updates",
                "Wait for the maintenance window to complete",
                "Consider using a fallback strategy in your application"
            ]
        }
        
        return suggestions_map.get(status_code, [
            "Check the API documentation for this error code",
            "Try your request again after a short delay",
            "Contact support if the issue persists",
            "Enable debug logging to get more detailed error information"
        ])


class AuthenticationError(HyperClovaXError):
    """
    Authentication failed - usually indicates API key issues.
    
    This error is raised when there are problems with API key authentication,
    such as missing, invalid, or expired API keys.
    
    Examples:
        >>> # Missing API key
        >>> client = HyperClovaX()  # No api_key or env var
        AuthenticationError: API key is required...
        
        >>> # Invalid API key format
        >>> client = HyperClovaX(api_key="invalid_key")
        AuthenticationError: API key appears to be invalid...
    """
    
    def __init__(self, message: str, suggestion_type: str = "missing"):
        suggestions_map = {
            "missing": [
                "Set the HYPERCLOVAX_API_KEY environment variable",
                "Pass api_key parameter when creating HyperClovaX client",
                "Get your API key from the HyperClovaX dashboard",
                "Example: client = HyperClovaX(api_key='your-key-here')"
            ],
            "invalid": [
                "Check that your API key is copied correctly (no extra spaces)",
                "Verify your API key hasn't expired",
                "Try regenerating your API key from the dashboard",
                "Ensure you're using the correct API key for your environment"
            ],
            "permissions": [
                "Verify your API key has access to the requested model",
                "Check your account's subscription and usage limits", 
                "Contact support to verify your account permissions",
                "Try using a different model that your account has access to"
            ]
        }
        
        super().__init__(
            message,
            suggestions=suggestions_map.get(suggestion_type, suggestions_map["missing"]),
            error_code="AUTH_ERROR"
        )


class RateLimitError(HyperClovaXError):
    """
    Rate limit exceeded - too many requests sent too quickly.
    
    This error occurs when you exceed the API's rate limits. Rate limits
    help ensure fair usage and prevent service overload.
    
    Types of rate limits:
    - Requests per minute (RPM)
    - Tokens per minute (TPM) 
    - Requests per day (RPD)
    - Tokens per day (TPD)
    
    Attributes:
        model: The model that hit the rate limit
        limit_type: Type of limit exceeded (rpm, tpm, rpd, tpd)
        retry_after: Suggested wait time before retrying (seconds)
        current_usage: Current usage if available
        limit_value: The limit that was exceeded if available
    """
    
    def __init__(
        self, 
        model: str, 
        limit_type: str, 
        retry_after: Optional[float] = None,
        current_usage: Optional[int] = None,
        limit_value: Optional[int] = None
    ):
        self.model = model
        self.limit_type = limit_type
        self.retry_after = retry_after
        self.current_usage = current_usage
        self.limit_value = limit_value
        
        # Create detailed message
        message = f"Rate limit exceeded for model '{model}' ({limit_type.upper()})"
        if retry_after:
            message += f". Retry after {retry_after} seconds"
        if current_usage and limit_value:
            message += f". Usage: {current_usage}/{limit_value}"
        
        suggestions = [
            f"Wait at least {retry_after or 60} seconds before retrying",
            "Implement exponential backoff in your retry logic",
            "Reduce the frequency of your API calls",
            "Consider batching multiple requests together",
            "Enable rate limiting in the SDK: HyperClovaX(enable_rate_limiting=True)",
            "Upgrade your plan for higher rate limits if needed",
            "Use asyncio for better concurrency management"
        ]
        
        # Add specific suggestions based on limit type
        if limit_type.lower() in ['tpm', 'tpd']:
            suggestions.extend([
                "Reduce max_tokens in your requests to use fewer tokens",
                "Use shorter prompts where possible",
                "Consider using a more efficient model if available"
            ])
        
        super().__init__(
            message,
            suggestions=suggestions,
            error_code="RATE_LIMIT",
            context={
                "model": model,
                "limit_type": limit_type,
                "retry_after": retry_after,
                "usage": current_usage,
                "limit": limit_value
            }
        )


class ValidationError(HyperClovaXError):
    """
    Input validation failed - request parameters are invalid.
    
    This error occurs when the SDK detects invalid input before sending
    the request to the API. It helps catch common mistakes early.
    
    Common validation issues:
    - Missing required parameters
    - Invalid parameter types or values
    - Incompatible feature combinations
    - Exceeding size/length limits
    
    Examples:
        >>> # Invalid temperature value
        >>> client.chat_completion(model="hcx-005", messages=[], temperature=2.0)
        ValidationError: temperature must be between 0.0 and 1.0
        
        >>> # Missing messages
        >>> client.chat_completion(model="hcx-005", messages=[])
        ValidationError: messages list cannot be empty
    """
    
    def __init__(
        self, 
        message: str, 
        parameter: Optional[str] = None,
        valid_values: Optional[List[Any]] = None,
        provided_value: Optional[Any] = None
    ):
        # Generate specific suggestions based on the validation error
        suggestions = ["Check the parameter documentation and correct the value"]
        
        if parameter:
            suggestions.append(f"The '{parameter}' parameter is causing the issue")
        
        if valid_values:
            if len(valid_values) <= 10:  # Show valid values if not too many
                suggestions.append(f"Valid values are: {', '.join(map(str, valid_values))}")
            else:
                suggestions.append(f"There are {len(valid_values)} valid values - check the documentation")
        
        if provided_value is not None:
            suggestions.append(f"You provided: {provided_value}")
        
        # Add common validation suggestions
        suggestions.extend([
            "Double-check parameter spelling and case sensitivity",
            "Verify parameter types match the expected types",
            "Check the API documentation for parameter requirements",
            "Use the debug logging to see the exact request being sent"
        ])
        
        super().__init__(
            message,
            suggestions=suggestions,
            error_code="VALIDATION_ERROR",
            context={
                "parameter": parameter,
                "provided_value": provided_value,
                "valid_values": valid_values
            }
        )


class ModelNotSupportedError(HyperClovaXError):
    """
    Requested feature is not supported by the specified model.
    
    Different HyperClovaX models support different features. This error
    helps you understand which features are available for each model.
    
    Model Feature Support:
    - HCX-005: Basic chat, images, function calling
    - HCX-007: Advanced features, thinking, structured output
    - HCX-DASH-002: Optimized chat completions
    
    Examples:
        >>> # Trying to use thinking with unsupported model
        >>> client.chat_completion(
        ...     model="hcx-005", 
        ...     messages=[...], 
        ...     thinking_effort="high"
        ... )
        ModelNotSupportedError: Model hcx-005 does not support thinking
    """
    
    def __init__(self, model: str, feature: str):
        self.model = model
        self.feature = feature
        
        # Model capabilities mapping
        model_features = {
            "hcx-005": ["chat", "images", "function_calling"],
            "hcx-007": ["chat", "function_calling", "thinking"],  # structured_output not yet supported by API
            "hcx-dash-002": ["chat"]  # Only basic chat, no images or function calling
        }
        
        # Generate specific suggestions
        suggestions = [
            f"The '{feature}' feature is not supported by model '{model}'"
        ]
        
        # Suggest alternative models
        for model_name, features in model_features.items():
            if feature in features and model_name != model:
                suggestions.append(f"Try using model '{model_name}' which supports {feature}")
        
        # Add general suggestions
        suggestions.extend([
            "Check the model capabilities documentation",
            "Verify you're using the correct model for your use case",
            f"Remove the {feature}-related parameters to use {model}",
            "Consider upgrading to a model with more features if needed"
        ])
        
        # Show what the current model supports
        if model in model_features:
            supported = ", ".join(model_features[model])
            suggestions.append(f"Model '{model}' supports: {supported}")
        
        super().__init__(
            f"Model '{model}' does not support '{feature}'",
            suggestions=suggestions,
            error_code="MODEL_FEATURE_NOT_SUPPORTED",
            context={
                "model": model,
                "feature": feature,
                "supported_models": [m for m, f in model_features.items() if feature in f]
            }
        )


class TokenLimitError(HyperClovaXError):
    """
    Token count exceeds model limits or requirements.
    
    This error occurs when token-related constraints are violated,
    such as exceeding maximum input tokens or not meeting minimum
    token requirements for certain features.
    
    Examples:
        >>> # Function calling requires minimum tokens
        >>> client.chat_completion(
        ...     model="hcx-005",
        ...     messages=[...],
        ...     tools=[...],
        ...     max_tokens=512  # Too low for function calling
        ... )
        TokenLimitError: Function calling requires max_tokens >= 1024
    """
    
    def __init__(
        self, 
        message: str,
        token_type: str = "general",
        current_tokens: Optional[int] = None,
        limit_tokens: Optional[int] = None,
        model: Optional[str] = None
    ):
        suggestions = []
        
        if token_type == "max_tokens_too_low":
            suggestions.extend([
                f"Increase max_tokens to at least {limit_tokens} for this feature",
                "Function calling requires more tokens for tool responses",
                "Consider if you really need function calling for this request"
            ])
        elif token_type == "input_too_long":
            suggestions.extend([
                "Reduce the length of your input messages",
                "Split long requests into smaller chunks",
                "Use summarization to condense long content",
                f"Current input is ~{current_tokens} tokens, limit is {limit_tokens}"
            ])
        elif token_type == "request_too_large":
            suggestions.extend([
                "Reduce the size of your request payload",
                "Remove unnecessary parameters or content",
                "Split large requests into multiple smaller requests",
                "Check for accidentally included large data"
            ])
        
        suggestions.extend([
            "Use tokenization tools to count tokens in your input",
            "Enable debug logging to see token usage",
            "Check the model documentation for token limits",
            "Consider using a model with higher token limits if available"
        ])
        
        super().__init__(
            message,
            suggestions=suggestions,
            error_code="TOKEN_LIMIT_ERROR",
            context={
                "token_type": token_type,
                "current_tokens": current_tokens,
                "limit_tokens": limit_tokens,
                "model": model
            }
        )


class ConfigurationError(HyperClovaXError):
    """
    Client configuration is invalid or incomplete.
    
    This error occurs when the SDK client is not properly configured,
    such as missing required settings or incompatible options.
    
    Examples:
        >>> # Missing API key
        >>> client = HyperClovaX()  # No api_key and no env var
        ConfigurationError: API key is required
        
        >>> # Invalid timeout
        >>> client = HyperClovaX(api_key="...", timeout=-1)
        ConfigurationError: timeout must be positive
    """
    
    def __init__(
        self, 
        message: str,
        config_parameter: Optional[str] = None,
        suggested_value: Optional[Any] = None
    ):
        suggestions = ["Check your client configuration"]
        
        if config_parameter:
            suggestions.append(f"The '{config_parameter}' parameter needs to be corrected")
        
        if suggested_value is not None:
            suggestions.append(f"Try setting it to: {suggested_value}")
        
        suggestions.extend([
            "Review the HyperClovaX client initialization documentation",
            "Check environment variables are set correctly",
            "Verify all required configuration is provided",
            "Use the examples in the documentation as a reference"
        ])
        
        super().__init__(
            message,
            suggestions=suggestions,
            error_code="CONFIG_ERROR",
            context={
                "config_parameter": config_parameter,
                "suggested_value": suggested_value
            }
        )