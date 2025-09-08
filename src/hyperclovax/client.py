"""Main client for HyperClovaX SDK."""

import os
import json
from typing import Optional, List, Dict, Any, Union, Generator, AsyncGenerator, Tuple
import httpx
from httpx import Response
import asyncio

from .constants import (
    Model, ThinkingEffort, BASE_URL, CHAT_COMPLETIONS_ENDPOINT,
    EMBEDDING_ENDPOINT, MODEL_CONFIGS, DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P, DEFAULT_TOP_K, DEFAULT_REPETITION_PENALTY,
    DEFAULT_TIMEOUT, THINKING_TIMEOUTS
)
from .models import (
    ChatCompletionRequest, ChatCompletionResponse,
    EmbeddingRequest, EmbeddingResponse,
    Message, Tool, ResponseFormat
)
from .exceptions import (
    APIError, ValidationError, ModelNotSupportedError, 
    AuthenticationError, TokenLimitError, ConfigurationError
)
from .rate_limiter import RateLimiter


class HyperClovaX:
    """
    Main client for HyperClovaX API.
    
    The HyperClovaX client provides a simple interface to interact with Naver's
    HyperClovaX API models. It supports chat completions, embeddings, function calling,
    structured output, and more advanced features like thinking and streaming.
    
    Key Features:
        - Chat completions with multiple models (HCX-005, HCX-007, HCX-DASH-002)
        - Text embeddings with 1024-dimensional vectors
        - Function calling for tool integration
        - Structured JSON output (HCX-007 only)
        - Thinking mode for enhanced reasoning (HCX-007 only)
        - Image understanding capabilities
        - Streaming responses for real-time applications
        - Built-in rate limiting and error handling
        - Async/await support for high-performance applications
    
    Quick Start:
        >>> # Basic setup
        >>> import os
        >>> from hyperclovax import HyperClovaX
        >>> 
        >>> client = HyperClovaX(api_key="your-api-key")
        >>> # or use environment variable
        >>> os.environ["HYPERCLOVAX_API_KEY"] = "your-api-key"
        >>> client = HyperClovaX()
        
        >>> # Simple chat
        >>> response = client.chat_completion(
        ...     model="hcx-005",
        ...     messages=[{"role": "user", "content": "Hello!"}]
        ... )
        >>> print(response.message.content)
    
    Advanced Examples:
        >>> # With function calling
        >>> tools = [Tool(
        ...     type="function",
        ...     function=Function(
        ...         name="get_weather",
        ...         description="Get current weather",
        ...         parameters=FunctionParameter(
        ...             type="object",
        ...             properties={"location": {"type": "string"}},
        ...             required=["location"]
        ...         )
        ...     )
        ... )]
        >>> response = client.chat_completion(
        ...     model="hcx-005",
        ...     messages=[{"role": "user", "content": "What's the weather in Seoul?"}],
        ...     tools=tools,
        ...     max_tokens=2000
        ... )
        
        >>> # With thinking mode (HCX-007 only)
        >>> response = client.chat_completion(
        ...     model="hcx-007",
        ...     messages=[{"role": "user", "content": "Solve this complex problem..."}],
        ...     thinking_effort="high",
        ...     max_completion_tokens=4000
        ... )
        
        >>> # Streaming responses
        >>> for chunk in client.chat_completion(
        ...     model="hcx-005",
        ...     messages=[{"role": "user", "content": "Tell me a story"}],
        ...     stream=True
        ... ):
        ...     if "choices" in chunk:
        ...         print(chunk["choices"][0]["delta"]["content"], end="")
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        request_id: Optional[str] = None,
        enable_rate_limiting: bool = True,
        timeout: float = DEFAULT_TIMEOUT
    ):
        """
        Initialize HyperClovaX client with configuration options.
        
        Args:
            api_key: Your HyperClovaX API key. If not provided, will look for 
                    HYPERCLOVAX_API_KEY environment variable. Get your key from
                    the HyperClovaX dashboard at https://clovastudio.naver.com
            base_url: Custom base URL for the API. Only change this if you need
                     to use a different endpoint (e.g., for testing). Defaults to
                     the official HyperClovaX API endpoint.
            request_id: Optional request identifier for tracking and debugging.
                       This will be included in request headers for correlation.
            enable_rate_limiting: Whether to enable client-side rate limiting to
                                prevent exceeding API limits. Recommended to keep True.
            timeout: Request timeout in seconds. Increase for longer operations
                    like complex thinking tasks or large streaming responses.
        
        Raises:
            AuthenticationError: If no API key is provided via parameter or env var
            ConfigurationError: If configuration parameters are invalid
            
        Examples:
            >>> # Using environment variable (recommended)
            >>> import os
            >>> os.environ["HYPERCLOVAX_API_KEY"] = "your-api-key-here"
            >>> client = HyperClovaX()
            
            >>> # Passing API key directly
            >>> client = HyperClovaX(api_key="your-api-key-here")
            
            >>> # With custom configuration
            >>> client = HyperClovaX(
            ...     api_key="your-key",
            ...     timeout=120.0,  # 2 minute timeout
            ...     enable_rate_limiting=True,
            ...     request_id="my-app-v1"
            ... )
            
            >>> # For high-volume applications
            >>> client = HyperClovaX(
            ...     enable_rate_limiting=False,  # Handle rate limiting yourself
            ...     timeout=30.0  # Shorter timeout for faster failures
            ... )
        
        Note:
            Always keep your API key secure! Never commit it to version control.
            Use environment variables or secure configuration management.
        """
        # Validate timeout parameter
        if timeout <= 0:
            raise ConfigurationError(
                "timeout must be positive",
                config_parameter="timeout",
                suggested_value="60.0"
            )
        
        # Get and validate API key
        self.api_key = api_key or os.getenv("HYPERCLOVAX_API_KEY")
        if not self.api_key:
            raise AuthenticationError(
                "API key is required. Set HYPERCLOVAX_API_KEY environment variable or pass api_key parameter.",
                suggestion_type="missing"
            )
        
        # Validate API key format (basic check)
        if len(self.api_key.strip()) < 10:
            raise AuthenticationError(
                "API key appears to be invalid (too short). Please check your API key.",
                suggestion_type="invalid"
            )
        
        self.base_url = base_url or BASE_URL
        self.request_id = request_id
        self.timeout = timeout
        
        # Initialize rate limiter
        self.rate_limiter = RateLimiter() if enable_rate_limiting else None
        
        # HTTP clients with proper error handling
        try:
            self._client = httpx.Client(timeout=timeout)
            self._async_client = httpx.AsyncClient(timeout=timeout)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to initialize HTTP clients: {str(e)}",
                config_parameter="timeout"
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.aclose()

    def close(self):
        """Close HTTP client."""
        self._client.close()

    async def aclose(self):
        """Close async HTTP client."""
        await self._async_client.aclose()

    def _get_headers(self) -> Dict[str, str]:
        """Get request headers."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        if self.request_id:
            headers["X-NCP-CLOVASTUDIO-REQUEST-ID"] = self.request_id
        return headers

    def _serialize_response_format(self, response_format: ResponseFormat) -> Dict[str, Any]:
        """Serialize ResponseFormat to API-required camelCase dict.
        
        Enforce:
            - type must be 'json'
            - schema must be provided
        """
        # Validate type
        if getattr(response_format, "type", None) != "json":
            raise ValidationError(
                "responseFormat.type must be 'json'",
                parameter="response_format.type",
                valid_values=["json"],
                provided_value=getattr(response_format, "type", None)
            )
        # Validate schema
        schema = getattr(response_format, "schema_", None)
        if not schema:
            raise ValidationError(
                "responseFormat.schema is required",
                parameter="response_format.schema"
            )
        return {"type": "json", "schema": schema}

    def _validate_request(self, model: Model, request: ChatCompletionRequest):
        """
        Validate request against model capabilities and API constraints.
        
        This method performs comprehensive validation to catch common errors
        before sending the request to the API, providing helpful error messages
        and suggestions for junior developers.
        
        Args:
            model: The model being used for the request
            request: The chat completion request to validate
            
        Raises:
            ModelNotSupportedError: If the model doesn't support a requested feature
            ValidationError: If request parameters are invalid or incompatible
            TokenLimitError: If token-related constraints are violated
        """
        config = MODEL_CONFIGS[model]
        
        # Check thinking support
        if request.thinking and not config["supports_thinking"]:
            raise ModelNotSupportedError(model.value, "thinking")
        
        # Check structured output support
        if request.response_format and not config["supports_structured_output"]:
            raise ModelNotSupportedError(model.value, "structured_output")
        
        # Check function calling support
        if request.tools and not config["supports_function_calling"]:
            raise ModelNotSupportedError(model.value, "function_calling")
        
        # Check function calling minimum token validation (maxTokens >= 1024)
        if request.tools:
            max_tokens_value = None
            if hasattr(request, 'max_tokens') and request.max_tokens is not None:
                max_tokens_value = request.max_tokens
            elif hasattr(request, 'max_completion_tokens') and request.max_completion_tokens is not None:
                max_tokens_value = request.max_completion_tokens
            elif hasattr(request, 'maxTokens') and request.maxTokens is not None:
                max_tokens_value = request.maxTokens
            elif hasattr(request, 'maxcompletiontokens') and request.maxcompletiontokens is not None:
                max_tokens_value = request.maxcompletiontokens
            
            if max_tokens_value is not None and max_tokens_value < 1024:
                raise TokenLimitError(
                    "Function calling requires max_tokens to be at least 1024",
                    token_type="max_tokens_too_low",
                    current_tokens=max_tokens_value,
                    limit_tokens=1024,
                    model=model.value
                )
        
        # Check image support
        for msg in request.messages:
            if isinstance(msg.content, list):
                has_image = any(c.type == "image_url" for c in msg.content)
                if has_image and not config["supports_images"]:
                    raise ModelNotSupportedError(model.value, "images")
        
        # Check system message duplication (only 1 system message per request)
        system_message_count = sum(1 for msg in request.messages if msg.role == "system")
        if system_message_count > 1:
            raise ValidationError(
                "Only one system message is allowed per request",
                parameter="messages",
                provided_value=f"{system_message_count} system messages"
            )
        
        # Check if messages list is empty
        if not request.messages:
            raise ValidationError(
                "Messages list cannot be empty",
                parameter="messages",
                provided_value="empty list"
            )
        
        # Check request body size (<=50MB)
        request_dict = request.model_dump(by_alias=True, exclude_none=True)
        request_json = json.dumps(request_dict)
        request_size_bytes = len(request_json.encode('utf-8'))
        max_size_bytes = 50 * 1024 * 1024  # 50MB
        if request_size_bytes > max_size_bytes:
            raise TokenLimitError(
                f"Request body size ({request_size_bytes / (1024 * 1024):.2f}MB) exceeds maximum allowed size (50MB)",
                token_type="request_too_large",
                current_tokens=request_size_bytes,
                limit_tokens=max_size_bytes,
                model=model.value
            )
        
        # Check incompatible features
        # Structured Output can only be used with thinking.effort=none or no thinking
        if request.response_format and request.thinking:
            # Allow structured output only when thinking.effort is None or "none"
            thinking_effort = getattr(request.thinking, 'effort', None)
            if thinking_effort is not None and thinking_effort != "none":
                raise ValidationError(
                    "Structured output can only be used with thinking.effort='none' or no thinking",
                    parameter="response_format and thinking.effort",
                    provided_value=f"Structured output with thinking.effort={thinking_effort}"
                )
        
        # Function calling and thinking incompatibility
        # Function calling IS allowed when thinking.effort is "none" or None
        if request.thinking and hasattr(request.thinking, 'effort') and request.thinking.effort not in [None, "none"]:
            if request.tools:
                raise ValidationError(
                    "Function calling cannot be used with thinking mode (except effort='none')",
                    parameter="tools and thinking"
                )

    def _process_response(self, response: Response) -> Dict[str, Any]:
        """Process API response."""
        if response.status_code != 200:
            try:
                error_data = response.json()
                status = error_data.get("status", {})
                raise APIError(
                    status_code=response.status_code,
                    message=status.get("message", "Unknown error"),
                    code=status.get("code")
                )
            except json.JSONDecodeError:
                raise APIError(
                    status_code=response.status_code,
                    message=response.text
                )
        
        data = response.json()
        if "status" in data and data["status"]["code"] != "20000":
            raise APIError(
                status_code=response.status_code,
                message=data["status"].get("message", "Unknown error"),
                code=data["status"].get("code")
            )
        
        return data.get("result", data)

    def _get_dynamic_timeout(self, thinking_effort: Optional[str] = None) -> float:
        """
        Get appropriate timeout based on thinking effort level.
        
        Higher thinking efforts require longer timeouts as they involve
        more complex reasoning and take more time to complete.
        
        Args:
            thinking_effort: The thinking effort level or None
            
        Returns:
            float: Timeout in seconds
        """
        if not thinking_effort or thinking_effort == ThinkingEffort.NONE:
            return self.timeout
        
        try:
            effort_enum = ThinkingEffort(thinking_effort)
            # Use the longer of the configured timeout or thinking-specific timeout
            return max(self.timeout, THINKING_TIMEOUTS.get(effort_enum, self.timeout))
        except ValueError:
            # Invalid thinking effort, use default timeout
            return self.timeout

    # Helper methods for common tasks
    def simple_chat(
        self,
        message: str,
        model: str = "hcx-005",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Simple chat interface for quick conversations.
        
        This is a simplified method for basic chat interactions without needing
        to construct message objects or handle complex responses.
        
        Args:
            message: The user message to send
            model: Model to use (defaults to hcx-005)
            temperature: Response creativity (0.0-1.0, default 0.7)
            max_tokens: Maximum tokens to generate (optional)
            
        Returns:
            str: The assistant's response content
            
        Examples:
            >>> client = HyperClovaX()
            >>> response = client.simple_chat("Hello, how are you?")
            >>> print(response)
            "Hello! I'm doing well, thank you for asking..."
            
            >>> # With custom settings
            >>> response = client.simple_chat(
            ...     "Write a short poem",
            ...     model="hcx-007",
            ...     temperature=0.9,
            ...     max_tokens=200
            ... )
        """
        try:
            messages = [{"role": "user", "content": message}]
            
            # Use appropriate token parameter based on model
            kwargs = {"temperature": temperature}
            if max_tokens:
                if model == "hcx-007":
                    kwargs["max_completion_tokens"] = max_tokens
                else:
                    kwargs["max_tokens"] = max_tokens
            
            response = self.chat_completion(
                model=model,
                messages=messages,
                **kwargs
            )
            return response.message.content
        except Exception as e:
            # Add context to help junior developers
            if hasattr(e, 'suggestions'):
                raise e
            else:
                raise ValidationError(
                    f"Simple chat failed: {str(e)}. Try using the full chat_completion method for more control.",
                    parameter="simple_chat"
                )
    
    def ask_with_context(
        self,
        question: str,
        context: str,
        model: str = "hcx-005",
        temperature: float = 0.3
    ) -> str:
        """
        Ask a question with provided context for better accuracy.
        
        This helper method formats a question-answering prompt with context,
        which is useful for RAG (Retrieval-Augmented Generation) applications.
        
        Args:
            question: The question to ask
            context: Background context to help answer the question
            model: Model to use (defaults to hcx-005)
            temperature: Response creativity (lower for factual answers)
            
        Returns:
            str: The assistant's answer based on the provided context
            
        Examples:
            >>> context = "The company was founded in 2010 and has 500 employees."
            >>> answer = client.ask_with_context(
            ...     "When was the company founded?",
            ...     context
            ... )
            >>> print(answer)
            "Based on the provided context, the company was founded in 2010."
        """
        system_message = (
            "You are a helpful assistant. Answer the user's question based on the provided context. "
            "If the context doesn't contain enough information to answer the question, "
            "please say so clearly."
        )
        
        user_message = f"Context: {context}\n\nQuestion: {question}"
        
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]
        
        response = self.chat_completion(
            model=model,
            messages=messages,
            temperature=temperature
        )
        return response.message.content
    
    def continue_conversation(
        self,
        conversation: List[Dict[str, str]],
        new_message: str,
        model: str = "hcx-005"
    ) -> tuple[str, List[Dict[str, str]]]:
        """
        Continue an existing conversation by adding a new message.
        
        This helper method makes it easy to maintain conversation history
        and get responses while automatically managing the message format.
        
        Args:
            conversation: List of previous messages in format [{"role": "...", "content": "..."}]
            new_message: The new user message to add
            model: Model to use (defaults to hcx-005)
            
        Returns:
            tuple: (assistant_response, updated_conversation)
            
        Examples:
            >>> conversation = []
            >>> 
            >>> # First message
            >>> response, conversation = client.continue_conversation(
            ...     conversation, "Hello, I'm working on a Python project"
            ... )
            >>> print(f"Assistant: {response}")
            
            >>> # Continue the conversation
            >>> response, conversation = client.continue_conversation(
            ...     conversation, "Can you help me with error handling?"
            ... )
            >>> print(f"Assistant: {response}")
            
            >>> # The conversation list now contains the full history
            >>> print(f"Total messages: {len(conversation)}")
        """
        # Create a copy to avoid modifying the original
        updated_conversation = conversation.copy()
        updated_conversation.append({"role": "user", "content": new_message})
        
        response = self.chat_completion(
            model=model,
            messages=updated_conversation
        )
        
        assistant_response = response.message.content
        updated_conversation.append({"role": "assistant", "content": assistant_response})
        
        return assistant_response, updated_conversation
    
    def analyze_image_with_text(
        self,
        image_url: str,
        question: str,
        model: str = "hcx-005"
    ) -> str:
        """
        Analyze an image with a text question.
        
        This helper method simplifies image analysis by automatically formatting
        the multimodal message structure required for image understanding.
        
        Args:
            image_url: URL of the image to analyze
            question: Question about the image
            model: Model to use (must support images)
            
        Returns:
            str: The assistant's analysis of the image
            
        Examples:
            >>> response = client.analyze_image_with_text(
            ...     "https://example.com/chart.png",
            ...     "What does this chart show?"
            ... )
            >>> print(response)
            
            >>> response = client.analyze_image_with_text(
            ...     "https://example.com/document.jpg",
            ...     "Can you extract the text from this document?"
            ... )
        """
        from .models import TextContent, ImageContent, ImageUrl, Message
        
        # Create multimodal message
        content = [
            TextContent(type="text", text=question),
            ImageContent(type="image_url", image_url=ImageUrl(url=image_url))
        ]
        
        messages = [Message(role="user", content=content)]
        
        response = self.chat_completion(model=model, messages=messages)
        return response.message.content

    # Async convenience methods
    async def asimple_chat(
        self,
        prompt: str,
        model: Union[str, Model] = Model.HCX_005,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        stream: bool = False
    ) -> Union[str, AsyncGenerator]:
        """
        Async version of simple_chat.
        
        Send a simple message and get a response asynchronously.
        
        Args:
            prompt: The message to send
            model: Model to use (default: HCX-005)
            temperature: Response randomness (0.0-1.0)
            max_tokens: Max tokens for HCX-005/DASH-002
            max_completion_tokens: Max tokens for HCX-007
            stream: Whether to stream the response
            
        Returns:
            str: The assistant's response (if stream=False)
            AsyncGenerator: Async generator yielding chunks (if stream=True)
        """
        messages = [Message(role="user", content=prompt)]
        
        response = await self.achat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens,
            stream=stream
        )
        
        if stream:
            return response
        
        return response.message.content
    
    async def aask_with_context(
        self,
        question: str,
        context: str,
        model: Union[str, Model] = Model.HCX_005,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None
    ) -> str:
        """
        Async version of ask_with_context.
        
        Ask a question with provided context asynchronously.
        
        Args:
            question: The question to ask
            context: The context to reference
            model: Model to use
            system_prompt: Optional system message
            temperature: Response randomness
            max_tokens: Max tokens for HCX-005/DASH-002
            max_completion_tokens: Max tokens for HCX-007
            
        Returns:
            str: The assistant's response
        """
        messages = []
        
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        
        user_content = f"Context:\n{context}\n\nQuestion: {question}"
        messages.append(Message(role="user", content=user_content))
        
        response = await self.achat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens
        )
        
        return response.message.content
    
    async def acontinue_conversation(
        self,
        messages: List[Union[Message, Dict[str, Any]]],
        new_message: str,
        model: Union[str, Model] = Model.HCX_005,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None
    ) -> Tuple[str, List[Message]]:
        """
        Async version of continue_conversation.
        
        Continue an existing conversation asynchronously.
        
        Args:
            messages: Previous conversation messages
            new_message: New user message to add
            model: Model to use
            temperature: Response randomness
            max_tokens: Max tokens for HCX-005/DASH-002
            max_completion_tokens: Max tokens for HCX-007
            
        Returns:
            tuple: (assistant_response, updated_messages)
        """
        # Convert dict messages to Message objects
        processed_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                processed_messages.append(Message(**msg))
            else:
                processed_messages.append(msg)
        
        # Add new user message
        updated_messages = processed_messages + [Message(role="user", content=new_message)]
        
        response = await self.achat_completion(
            model=model,
            messages=updated_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens
        )
        
        # Add assistant response to messages
        updated_messages.append(response.message)
        
        return response.message.content, updated_messages
    
    async def aanalyze_image_with_text(
        self,
        image_url: str,
        prompt: str = "What's in this image?",
        model: Union[str, Model] = Model.HCX_005,
        temperature: float = 0.3,
        max_tokens: int = 2000
    ) -> str:
        """
        Async version of analyze_image_with_text.
        
        Analyze an image with text prompt asynchronously (HCX-005 only).
        
        Args:
            image_url: URL of the image to analyze
            prompt: Text prompt for analysis
            model: Model to use (must support vision)
            temperature: Response randomness
            max_tokens: Maximum tokens to generate
            
        Returns:
            str: The analysis result
        """
        if isinstance(model, str):
            model = Model(model)
        
        if model != Model.HCX_005:
            raise ModelNotSupportedError(
                f"Model {model.value} does not support image analysis. Use HCX-005 instead."
            )
        
        content = [
            TextContent(type="text", text=prompt),
            ImageContent(type="image_url", image_url=ImageUrl(url=image_url))
        ]
        
        messages = [Message(role="user", content=content)]
        
        response = await self.achat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.message.content
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """
        Get information about a specific model's capabilities.
        
        This helper method returns detailed information about what features
        a model supports, helping junior developers choose the right model.
        
        Args:
            model_name: Name of the model to get info about
            
        Returns:
            dict: Model capabilities and information
            
        Examples:
            >>> info = client.get_model_info("hcx-007")
            >>> print(f"Supports thinking: {info['supports_thinking']}")
            >>> print(f"Features: {', '.join(info['features'])}")
            
            >>> # Check if model supports function calling
            >>> if client.get_model_info("hcx-005")["supports_function_calling"]:
            ...     print("This model can use tools!")
        """
        from .constants import MODEL_CONFIGS, Model
        
        try:
            model_enum = Model(model_name)
        except ValueError:
            available_models = [model.value for model in Model]
            raise ValidationError(
                f"Unknown model '{model_name}'",
                parameter="model",
                valid_values=available_models,
                provided_value=model_name
            )
        
        config = MODEL_CONFIGS[model_enum]
        
        # Create user-friendly feature list
        features = []
        if config["supports_thinking"]:
            features.append("thinking")
        if config["supports_structured_output"]:
            features.append("structured_output")
        if config["supports_function_calling"]:
            features.append("function_calling")
        if config["supports_images"]:
            features.append("images")
        features.append("chat_completion")  # All models support basic chat
        
        return {
            "model": model_name,
            "supports_thinking": config["supports_thinking"],
            "supports_structured_output": config["supports_structured_output"],
            "supports_function_calling": config["supports_function_calling"],
            "supports_images": config["supports_images"],
            "features": features,
            "description": self._get_model_description(model_name)
        }
    
    def _get_model_description(self, model_name: str) -> str:
        """Get user-friendly description of model capabilities."""
        descriptions = {
            "hcx-005": "General-purpose chat model with function calling and image support. Good balance of capability and speed.",
            "hcx-007": "Advanced model with thinking mode and structured output. Best for complex reasoning tasks.",
            "hcx-dash-002": "Optimized chat model focused on speed and efficiency. Great for high-volume applications."
        }
        return descriptions.get(model_name, "HyperClovaX language model")
    
    def list_available_models(self) -> List[Dict[str, Any]]:
        """
        Get a list of all available models with their capabilities.
        
        This helper method provides an overview of all models and their features,
        helping junior developers understand their options.
        
        Returns:
            list: List of model information dictionaries
            
        Examples:
            >>> models = client.list_available_models()
            >>> for model in models:
            ...     print(f"{model['model']}: {model['description']}")
            ...     print(f"  Features: {', '.join(model['features'])}")
        """
        from .constants import Model
        
        return [self.get_model_info(model.value) for model in Model]
    
    def estimate_tokens(self, text: str) -> int:
        """
        Rough estimation of token count for text.
        
        This helper method provides a quick token count estimate to help
        junior developers understand token usage before making requests.
        Note: This is a rough approximation, actual token counts may vary.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            int: Estimated token count
            
        Examples:
            >>> text = "Hello, how are you doing today?"
            >>> tokens = client.estimate_tokens(text)
            >>> print(f"Estimated tokens: {tokens}")
            
            >>> # Check if text is too long for embedding
            >>> if client.estimate_tokens(long_text) > 8000:
            ...     print("Text might be too long for embedding")
        """
        # Simple estimation: roughly 4 characters per token for English text
        # This is a rough approximation and actual tokenization may differ
        return max(len(text) // 4, 1)

    def chat_completion(
        self,
        model: Union[str, Model],
        messages: List[Union[Message, Dict[str, Any]]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[List[str]] = None,
        seed: Optional[int] = None,
        thinking_effort: Optional[str] = None,
        tools: Optional[List[Tool]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[ResponseFormat] = None,
        include_ai_filters: bool = False,
        stream: bool = False
    ) -> Union[ChatCompletionResponse, Generator]:
        """
        Create a chat completion with the HyperClovaX API.
        
        This is the main method for generating responses from HyperClovaX models.
        It supports a wide range of features including basic chat, function calling,
        thinking mode, structured output, image understanding, and streaming.
        
        Args:
            model: Model to use ("hcx-005", "hcx-007", or "hcx-dash-002")
            messages: List of conversation messages. Can be dict or Message objects.
                     Each message should have "role" and "content" fields.
            temperature: Controls randomness in responses (0.0-1.0). 
                        Lower values = more focused, Higher values = more creative.
                        Default varies by model (typically 0.7).
            top_p: Nucleus sampling parameter (0.0-1.0). Controls diversity by
                  considering only tokens with cumulative probability up to top_p.
            top_k: Top-k sampling parameter (1-128). Considers only the top k
                  most likely tokens at each step.
            max_tokens: Maximum tokens to generate (for HCX-005, HCX-DASH-002 only).
                       Don't use with HCX-007 - use max_completion_tokens instead.
            max_completion_tokens: Maximum tokens to generate (for HCX-007 only).
                                  Function calling requires at least 1024 tokens.
            repetition_penalty: Penalty for repeating tokens (0.0-2.0). 
                               Values > 1.0 discourage repetition.
            stop: List of stop sequences. Generation stops when any sequence is encountered.
            seed: Random seed for reproducible outputs (0-4294967295). Same seed with
                 same inputs should produce same outputs.
            thinking_effort: Thinking effort level for HCX-007 ("low", "medium", "high").
                           Enables step-by-step reasoning before answering.
            tools: List of function calling tools. Each tool defines a function the
                  model can call. Requires max_tokens >= 1024.
            tool_choice: Controls tool usage ("none", "auto", or specific tool).
                        "none" = don't use tools, "auto" = model decides.
            response_format: Structured output format (HCX-007 only). Ensures JSON
                           response matching provided schema.
            include_ai_filters: Whether to include AI safety filter results in response.
            stream: Whether to stream the response in real-time chunks.
                   
        Returns:
            ChatCompletionResponse: Complete response object with message, usage, etc.
            Generator: If stream=True, yields response chunks as they arrive.
            
        Raises:
            ModelNotSupportedError: If requested feature isn't supported by the model
            ValidationError: If parameters are invalid or incompatible
            TokenLimitError: If token limits are exceeded
            APIError: If the API request fails
            
        Examples:
            Basic Chat:
                >>> client = HyperClovaX()
                >>> response = client.chat_completion(
                ...     model="hcx-005",
                ...     messages=[
                ...         {"role": "user", "content": "Hello, how are you?"}
                ...     ]
                ... )
                >>> print(response.message.content)
                
            Conversation with System Message:
                >>> messages = [
                ...     {"role": "system", "content": "You are a helpful coding assistant."},
                ...     {"role": "user", "content": "Explain Python decorators"}
                ... ]
                >>> response = client.chat_completion("hcx-005", messages)
                
            Creative Writing (High Temperature):
                >>> response = client.chat_completion(
                ...     model="hcx-007",
                ...     messages=[{"role": "user", "content": "Write a short sci-fi story"}],
                ...     temperature=0.9,
                ...     max_completion_tokens=1000
                ... )
                
            Thinking Mode (HCX-007 only):
                >>> response = client.chat_completion(
                ...     model="hcx-007",
                ...     messages=[{"role": "user", "content": "Solve: What's 15% of 240?"}],
                ...     thinking_effort="high",
                ...     max_completion_tokens=2000
                ... )
                >>> print(f"Thinking: {response.message.thinking_content}")
                >>> print(f"Answer: {response.message.content}")
                
            Function Calling:
                >>> from hyperclovax.models import Tool, Function, FunctionParameter
                >>> 
                >>> tools = [Tool(
                ...     type="function",
                ...     function=Function(
                ...         name="get_weather",
                ...         description="Get current weather for a location",
                ...         parameters=FunctionParameter(
                ...             type="object",
                ...             properties={
                ...                 "location": {"type": "string", "description": "City name"},
                ...                 "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                ...             },
                ...             required=["location"]
                ...         )
                ...     )
                ... )]
                >>> 
                >>> response = client.chat_completion(
                ...     model="hcx-005",
                ...     messages=[{"role": "user", "content": "What's the weather in Seoul?"}],
                ...     tools=tools,
                ...     max_tokens=2000
                ... )
                >>> 
                >>> # Check if model wants to call a function
                >>> if response.message.tool_calls:
                ...     print("Model wants to call:", response.message.tool_calls[0])
                
            Structured Output (HCX-007 only):
                >>> from hyperclovax.models import ResponseFormat
                >>> 
                >>> schema = {
                ...     "type": "object",
                ...     "properties": {
                ...         "name": {"type": "string"},
                ...         "age": {"type": "number"},
                ...         "skills": {"type": "array", "items": {"type": "string"}}
                ...     },
                ...     "required": ["name", "age"]
                ... }
                >>> 
                >>> response = client.chat_completion(
                ...     model="hcx-007",
                ...     messages=[{"role": "user", "content": "Generate a person profile"}],
                ...     response_format=ResponseFormat(type="json_schema", schema=schema),
                ...     max_completion_tokens=1000
                ... )
                >>> import json
                >>> person = json.loads(response.message.content)
                
            Image Analysis:
                >>> from hyperclovax.models import TextContent, ImageContent, ImageUrl
                >>> 
                >>> content = [
                ...     TextContent(type="text", text="What's in this image?"),
                ...     ImageContent(type="image_url", 
                ...                 image_url=ImageUrl(url="https://example.com/image.jpg"))
                ... ]
                >>> 
                >>> response = client.chat_completion(
                ...     model="hcx-005",
                ...     messages=[{"role": "user", "content": content}]
                ... )
                
            Streaming Response:
                >>> stream = client.chat_completion(
                ...     model="hcx-005",
                ...     messages=[{"role": "user", "content": "Tell me a story"}],
                ...     stream=True
                ... )
                >>> 
                >>> for chunk in stream:
                ...     if "choices" in chunk:
                ...         delta = chunk["choices"][0].get("delta", {})
                ...         if "content" in delta:
                ...             print(delta["content"], end="", flush=True)
                
            Reproducible Output:
                >>> # Same seed + same input = same output
                >>> response1 = client.chat_completion(
                ...     model="hcx-005",
                ...     messages=[{"role": "user", "content": "Pick a random number"}],
                ...     seed=12345,
                ...     temperature=0.0
                ... )
                >>> 
                >>> response2 = client.chat_completion(
                ...     model="hcx-005", 
                ...     messages=[{"role": "user", "content": "Pick a random number"}],
                ...     seed=12345,
                ...     temperature=0.0
                ... )
                >>> # response1.message.content == response2.message.content
                
        Model-Specific Notes:
            HCX-005:
                - General-purpose model with good balance of speed and capability
                - Supports: basic chat, function calling, images
                - Use max_tokens parameter (not max_completion_tokens)
                - Good for: chatbots, content generation, function calling
                
            HCX-007:
                - Advanced model with enhanced reasoning capabilities
                - Supports: all features including thinking and structured output
                - Use max_completion_tokens parameter (not max_tokens)
                - Good for: complex reasoning, analysis, structured data extraction
                
            HCX-DASH-002:
                - Optimized for speed and efficiency
                - Supports: basic chat, function calling, images
                - Use max_tokens parameter (not max_completion_tokens)
                - Good for: high-volume applications, fast responses
                
        Token Management:
            - Use estimate_tokens() helper to check input length
            - Function calling requires max_tokens >= 1024
            - Longer thinking tasks may need higher token limits
            - Monitor usage with response.usage for cost tracking
            
        Error Handling:
            >>> try:
            ...     response = client.chat_completion(model="hcx-005", messages=[...])
            ... except ModelNotSupportedError as e:
            ...     print(f"Feature not supported: {e}")
            ...     print("Suggestions:", e.suggestions)
            ... except ValidationError as e:
            ...     print(f"Invalid parameters: {e}")
            ...     print("Fix:", e.suggestions[0])
            ... except APIError as e:
            ...     print(f"API error: {e}")
            ...     if e.status_code == 429:
            ...         print("Rate limited - wait before retrying")
        """
        # Convert model string to enum
        if isinstance(model, str):
            model = Model(model)
        
        # Convert dict messages to Message objects
        processed_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                processed_messages.append(Message(**msg))
            else:
                processed_messages.append(msg)
        
        # Build thinking config for HCX-007
        thinking = None
        if model == Model.HCX_007 and thinking_effort:
            thinking = {"effort": thinking_effort}
        
        # Determine which token parameter to use
        if model == Model.HCX_007:
            if max_tokens is not None:
                raise ValidationError("HCX-007 uses max_completion_tokens, not max_tokens")
            token_param = "max_completion_tokens"
            token_value = max_completion_tokens
        else:
            if max_completion_tokens is not None:
                raise ValidationError(f"{model.value} uses max_tokens, not max_completion_tokens")
            token_param = "max_tokens"
            token_value = max_tokens
        
        # Create request
        request_data = {
            "messages": [msg.model_dump(by_alias=True, exclude_none=True) for msg in processed_messages],
            "temperature": temperature or DEFAULT_TEMPERATURE,
            "topP": top_p or DEFAULT_TOP_P,
            "topK": top_k or DEFAULT_TOP_K,
            token_param: token_value,
            "repetitionPenalty": repetition_penalty or DEFAULT_REPETITION_PENALTY,
        }
        
        # Add optional parameters
        if stop:
            request_data["stop"] = stop
        if seed is not None:
            request_data["seed"] = seed
        if thinking:
            request_data["thinking"] = thinking
        if tools:
            request_data["tools"] = [t.model_dump(by_alias=True) for t in tools]
        if tool_choice:
            request_data["toolChoice"] = tool_choice
        if response_format:
            # Enforce camelCase responseFormat only
            request_data["responseFormat"] = self._serialize_response_format(response_format)
        if include_ai_filters:
            request_data["includeAiFilters"] = True
        
        # Create request object for validation
        request = ChatCompletionRequest(
            model=model.value,
            **{k: v for k, v in request_data.items() if k != token_param},
            **{token_param.replace("_", ""): token_value} if token_value else {}
        )
        
        # Validate request
        self._validate_request(model, request)
        
        # Apply rate limiting
        if self.rate_limiter:
            # Estimate tokens (rough estimation)
            estimated_tokens = len(json.dumps(request_data)) // 4
            if token_value:
                estimated_tokens += token_value
            self.rate_limiter.wait_if_needed(model.value, estimated_tokens)
        
        # Prepare URL and headers
        url = f"{self.base_url}{CHAT_COMPLETIONS_ENDPOINT}/{model.value}"
        headers = self._get_headers()
        
        if stream:
            headers["Accept"] = "text/event-stream"
            dynamic_timeout = self._get_dynamic_timeout(thinking_effort)
            return self._stream_chat_completion(url, headers, request_data, dynamic_timeout)
        
        # Get dynamic timeout for this request
        dynamic_timeout = self._get_dynamic_timeout(thinking_effort)
        
        # Make request with dynamic timeout
        response = self._client.post(
            url, 
            json=request_data, 
            headers=headers,
            timeout=dynamic_timeout
        )
        result = self._process_response(response)
        
        return ChatCompletionResponse(**result)

    def _stream_chat_completion(
        self, url: str, headers: Dict[str, str], data: Dict[str, Any], timeout: float
    ) -> Generator:
        """Stream chat completion response."""
        with self._client.stream("POST", url, json=data, headers=headers, timeout=timeout) as response:
            for line in response.iter_lines():
                # Handle Server-Sent Events format properly
                if line.startswith("data:"):
                    # Extract JSON data after "data:" prefix
                    json_data = line[5:].strip()  # Remove "data:" prefix and whitespace
                    if json_data:  # Skip empty data lines
                        try:
                            event_data = json.loads(json_data)
                            yield event_data
                        except json.JSONDecodeError:
                            continue
                # Skip other SSE metadata lines (id:, event:, empty lines)
                elif line.startswith(("id:", "event:")) or line == "":
                    continue

    async def _astream_chat_completion(self, url: str, headers: dict, request_data: dict, timeout: float):
        """Async streaming chat completion handler."""
        async with self._async_client.stream("POST", url, json=request_data, headers=headers, timeout=timeout) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                # Handle Server-Sent Events format properly
                if line.startswith("data:"):
                    # Extract JSON data after "data:" prefix
                    json_data = line[5:].strip()  # Remove "data:" prefix and whitespace
                    if json_data:  # Skip empty data lines
                        try:
                            event_data = json.loads(json_data)
                            yield event_data
                        except json.JSONDecodeError:
                            continue
                # Skip other SSE metadata lines (id:, event:, empty lines)
                elif line.startswith(("id:", "event:")) or line == "":
                    continue

    def embedding(self, text: str) -> EmbeddingResponse:
        """
        Create a 1024-dimensional embedding vector for text.
        
        Text embeddings are numerical representations that capture semantic meaning,
        useful for similarity search, clustering, recommendation systems, and RAG
        (Retrieval-Augmented Generation) applications.
        
        Args:
            text: Input text to create embedding for. Maximum length is 8192 tokens
                 (approximately 32,000 characters for English text).
                 
        Returns:
            EmbeddingResponse: Response containing the 1024-dimensional embedding vector
                              and token usage information.
                              
        Raises:
            ValidationError: If text is empty or exceeds token limits
            APIError: If the API request fails
            
        Examples:
            Basic Embedding:
                >>> client = HyperClovaX()
                >>> text = "HyperClovaX is a powerful language model"
                >>> response = client.embedding(text)
                >>> 
                >>> print(f"Embedding dimensions: {len(response.embedding)}")
                >>> print(f"Tokens used: {response.input_tokens}")
                >>> print(f"First 5 values: {response.embedding[:5]}")
                
            Similarity Search:
                >>> # Create embeddings for comparison
                >>> query = "What is machine learning?"
                >>> doc1 = "Machine learning is a subset of artificial intelligence"
                >>> doc2 = "Cooking is the art of preparing food"
                >>> 
                >>> query_emb = client.embedding(query).embedding
                >>> doc1_emb = client.embedding(doc1).embedding
                >>> doc2_emb = client.embedding(doc2).embedding
                >>> 
                >>> # Calculate cosine similarity
                >>> import numpy as np
                >>> def cosine_similarity(a, b):
                ...     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                >>> 
                >>> sim1 = cosine_similarity(query_emb, doc1_emb)
                >>> sim2 = cosine_similarity(query_emb, doc2_emb)
                >>> print(f"Query-Doc1 similarity: {sim1:.3f}")
                >>> print(f"Query-Doc2 similarity: {sim2:.3f}")
                
            Batch Processing with Token Estimation:
                >>> texts = ["Document 1 content...", "Document 2 content..."]
                >>> embeddings = []
                >>> 
                >>> for text in texts:
                ...     # Check token count before processing
                ...     estimated_tokens = client.estimate_tokens(text)
                ...     if estimated_tokens > 8000:
                ...         print(f"Text too long: {estimated_tokens} tokens, truncating...")
                ...         # Simple truncation (better to use proper tokenization)
                ...         text = text[:32000]  # Rough character limit
                ...     
                ...     response = client.embedding(text)
                ...     embeddings.append(response.embedding)
                ...     print(f"Processed text with {response.input_tokens} tokens")
                
            Error Handling:
                >>> try:
                ...     very_long_text = "word " * 10000  # Very long text
                ...     response = client.embedding(very_long_text)
                ... except ValidationError as e:
                ...     print(f"Validation error: {e}")
                ...     print("Suggestions:", e.suggestions)
                ... except APIError as e:
                ...     print(f"API error: {e}")
                ...     if e.status_code == 429:
                ...         print("Rate limited - wait before retrying")
                
        Use Cases:
            - Semantic Search: Find documents similar to a query
            - Recommendation Systems: Find similar items or content
            - Clustering: Group similar texts together
            - RAG Systems: Retrieve relevant context for generation
            - Classification: Use embeddings as features for ML models
            - Duplicate Detection: Find similar or duplicate content
            
        Technical Details:
            - Output: 1024-dimensional float vector
            - Model: Uses HyperClovaX's embedding model (separate from chat models)
            - Normalization: Vectors are typically normalized (unit length)
            - Similarity: Use cosine similarity for best results
            - Token Limit: Maximum 8192 tokens input (~32K characters)
            
        Performance Tips:
            - Cache embeddings for frequently used texts
            - Process texts in batches when possible
            - Use estimate_tokens() to check length before processing
            - Consider text preprocessing (cleaning, normalization)
            - Store embeddings in vector databases for large-scale search
        """
        request = EmbeddingRequest(text=text)
        
        # Apply rate limiting
        if self.rate_limiter:
            # Estimate tokens (rough estimation)
            estimated_tokens = len(text) // 4
            self.rate_limiter.wait_if_needed("embedding", estimated_tokens)
        
        url = f"{self.base_url}{EMBEDDING_ENDPOINT}"
        headers = self._get_headers()
        
        response = self._client.post(
            url,
            json=request.model_dump(),
            headers=headers
        )
        result = self._process_response(response)
        
        return EmbeddingResponse(**result)

    # Async methods
    async def achat_completion(
        self,
        model: Union[str, Model],
        messages: List[Union[Message, Dict[str, Any]]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[List[str]] = None,
        seed: Optional[int] = None,
        thinking_effort: Optional[str] = None,
        tools: Optional[List[Tool]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[ResponseFormat] = None,
        include_ai_filters: bool = False,
        stream: bool = False
    ) -> Union[ChatCompletionResponse, AsyncGenerator]:
        """
        Async version of chat_completion.
        
        Create a chat completion with the HyperClovaX API asynchronously.
        Supports all features of the synchronous version including basic chat,
        function calling, thinking mode, structured output, image understanding, and streaming.
        
        See chat_completion() for detailed documentation of parameters and usage examples.
        
        Returns:
            ChatCompletionResponse: Complete response object with message, usage, etc.
            AsyncGenerator: If stream=True, yields response chunks as they arrive.
        """
        # Convert model string to enum
        if isinstance(model, str):
            model = Model(model)
        
        # Convert dict messages to Message objects
        processed_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                processed_messages.append(Message(**msg))
            else:
                processed_messages.append(msg)
        
        # Build thinking config for HCX-007
        thinking = None
        if model == Model.HCX_007 and thinking_effort:
            thinking = {"effort": thinking_effort}
        
        # Determine which token parameter to use
        if model == Model.HCX_007:
            if max_tokens is not None:
                raise ValidationError("HCX-007 uses max_completion_tokens, not max_tokens")
            token_param = "max_completion_tokens"
            token_value = max_completion_tokens
        else:
            if max_completion_tokens is not None:
                raise ValidationError(f"{model.value} uses max_tokens, not max_completion_tokens")
            token_param = "max_tokens"
            token_value = max_tokens
        
        # Create request
        request_data = {
            "messages": [msg.model_dump(by_alias=True, exclude_none=True) for msg in processed_messages],
            "temperature": temperature or DEFAULT_TEMPERATURE,
            "topP": top_p or DEFAULT_TOP_P,
            "topK": top_k or DEFAULT_TOP_K,
            token_param: token_value,
            "repetitionPenalty": repetition_penalty or DEFAULT_REPETITION_PENALTY,
        }
        
        # Add optional parameters
        if stop:
            request_data["stop"] = stop
        if seed is not None:
            request_data["seed"] = seed
        if thinking:
            request_data["thinking"] = thinking
        if tools:
            request_data["tools"] = [t.model_dump(by_alias=True) for t in tools]
        if tool_choice:
            request_data["toolChoice"] = tool_choice
        if response_format:
            request_data["responseFormat"] = self._serialize_response_format(response_format)
        if include_ai_filters:
            request_data["includeAiFilters"] = True
        
        # Create request object for validation
        request = ChatCompletionRequest(
            model=model.value,
            **{k: v for k, v in request_data.items() if k != token_param},
            **{token_param.replace("_", ""): token_value} if token_value else {}
        )
        
        # Validate request
        self._validate_request(model, request)
        
        # Apply rate limiting
        if self.rate_limiter:
            estimated_tokens = len(json.dumps(request_data)) // 4
            if token_value:
                estimated_tokens += token_value
            self.rate_limiter.wait_if_needed(model.value, estimated_tokens)
        
        # Prepare URL and headers
        url = f"{self.base_url}{CHAT_COMPLETIONS_ENDPOINT}/{model.value}"
        headers = self._get_headers()
        
        if stream:
            headers["Accept"] = "text/event-stream"
            dynamic_timeout = self._get_dynamic_timeout(thinking_effort)
            return self._astream_chat_completion(url, headers, request_data, dynamic_timeout)
        
        # Get dynamic timeout for this request
        dynamic_timeout = self._get_dynamic_timeout(thinking_effort)
        
        # Make async request with dynamic timeout
        response = await self._async_client.post(
            url, 
            json=request_data, 
            headers=headers,
            timeout=dynamic_timeout
        )
        result = self._process_response(response)
        
        return ChatCompletionResponse(**result)

    async def aembedding(self, text: str) -> EmbeddingResponse:
        """Async version of embedding."""
        request = EmbeddingRequest(text=text)
        
        if self.rate_limiter:
            estimated_tokens = len(text) // 4
            self.rate_limiter.wait_if_needed("embedding", estimated_tokens)
        
        url = f"{self.base_url}{EMBEDDING_ENDPOINT}"
        headers = self._get_headers()
        
        response = await self._async_client.post(
            url,
            json=request.model_dump(),
            headers=headers
        )
        result = self._process_response(response)
        
        return EmbeddingResponse(**result)