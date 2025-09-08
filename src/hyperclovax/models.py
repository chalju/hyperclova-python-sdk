"""Pydantic models for HyperClovaX SDK."""

from typing import Optional, List, Dict, Any, Union, Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from enum import Enum


class Role(str, Enum):
    """Message roles."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ContentType(str, Enum):
    """Content types for messages."""
    TEXT = "text"
    IMAGE_URL = "image_url"


class TextContent(BaseModel):
    """Text content in a message."""
    type: Literal["text"] = "text"
    text: str


class ImageUrl(BaseModel):
    """Image URL content."""
    url: str
    
    model_config = ConfigDict(populate_by_name=True)


class DataUri(BaseModel):
    """Base64 encoded image data."""
    data: str
    
    model_config = ConfigDict(populate_by_name=True)


class ImageContent(BaseModel):
    """Image content in a message."""
    type: Literal["image_url"] = "image_url"
    image_url: Optional[ImageUrl] = Field(None, alias="imageUrl")
    data_uri: Optional[DataUri] = Field(None, alias="dataUri")

    @model_validator(mode='after')
    def validate_image_source(self):
        if self.image_url is None and self.data_uri is None:
            raise ValueError("Either image_url or data_uri must be provided")
        return self
    
    model_config = ConfigDict(populate_by_name=True)


class Message(BaseModel):
    """Chat message."""
    role: Role
    content: Union[str, List[Union[TextContent, ImageContent]]]
    tool_calls: Optional[List[Dict[str, Any]]] = Field(None, alias="toolCalls")
    tool_call_id: Optional[str] = Field(None, alias="toolCallId")
    thinking_content: Optional[str] = Field(None, alias="thinkingContent")

    model_config = ConfigDict(populate_by_name=True)


class FunctionParameter(BaseModel):
    """Function parameter schema."""
    type: str
    description: Optional[str] = None
    enum: Optional[List[str]] = None
    properties: Optional[Dict[str, Any]] = None
    required: Optional[List[str]] = None


class Function(BaseModel):
    """Function definition for function calling."""
    name: str
    description: str
    parameters: FunctionParameter


class Tool(BaseModel):
    """Tool definition."""
    type: Literal["function"] = "function"
    function: Function


class ToolChoice(BaseModel):
    """Tool choice configuration."""
    type: Optional[Literal["function"]] = "function"
    function: Optional[Dict[str, str]] = None


class ThinkingConfig(BaseModel):
    """Thinking configuration for HCX-007."""
    effort: str = Field(default="low")


class ResponseFormat(BaseModel):
    """Response format for structured output."""
    type: Literal["json"] = "json"
    schema_: Optional[Dict[str, Any]] = Field(None, alias="schema")
    
    model_config = ConfigDict(populate_by_name=True)
    
    @model_validator(mode='after')
    def validate_schema_format(self):
        """Ensure schema is provided for structured output."""
        if self.schema_ is None:
            raise ValueError("responseFormat.schema is required")
            
        return self


class ChatCompletionRequest(BaseModel):
    """Chat completion request."""
    model: str
    messages: List[Message]
    temperature: Optional[float] = Field(None, ge=0.0, le=1.0)
    top_p: Optional[float] = Field(None, gt=0.0, le=1.0, alias="topP")
    top_k: Optional[int] = Field(None, ge=0, le=128, alias="topK")
    max_tokens: Optional[int] = Field(None, alias="maxTokens")
    max_completion_tokens: Optional[int] = Field(None, alias="maxCompletionTokens")
    repetition_penalty: Optional[float] = Field(None, gt=0.0, le=2.0, alias="repetitionPenalty")
    stop: Optional[List[str]] = None
    seed: Optional[int] = Field(None, ge=0, le=4294967295)
    thinking: Optional[ThinkingConfig] = None
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Union[str, ToolChoice]] = Field(None, alias="toolChoice")
    response_format: Optional[ResponseFormat] = Field(None, alias="responseFormat")
    include_ai_filters: Optional[bool] = Field(None, alias="includeAiFilters")
    stream: Optional[bool] = False

    model_config = ConfigDict(populate_by_name=True)


class Usage(BaseModel):
    """Token usage information."""
    prompt_tokens: int = Field(alias="promptTokens")
    completion_tokens: int = Field(alias="completionTokens")
    total_tokens: int = Field(alias="totalTokens")
    completion_tokens_details: Optional[Dict[str, int]] = Field(None, alias="completionTokensDetails")

    model_config = ConfigDict(populate_by_name=True)


class AIFilter(BaseModel):
    """AI filter result."""
    group_name: str = Field(alias="groupName")
    name: str
    score: str
    result: Optional[str] = None

    model_config = ConfigDict(populate_by_name=True)


class ChatCompletionResponse(BaseModel):
    """Chat completion response."""
    message: Message
    finish_reason: str = Field(alias="finishReason")
    created: int
    seed: Optional[int] = None
    usage: Usage
    ai_filter: Optional[List[AIFilter]] = Field(None, alias="aiFilter")

    model_config = ConfigDict(populate_by_name=True)


class EmbeddingRequest(BaseModel):
    """Embedding request."""
    text: str = Field(..., max_length=50000)  # Allow more chars, validate by tokens
    
    @field_validator('text')
    def validate_token_limit(cls, v):
        """Validate that text doesn't exceed token limit."""
        from .utils import validate_embedding_input
        
        is_valid, token_count, limit = validate_embedding_input(v)
        if not is_valid:
            raise ValueError(
                f"Text exceeds token limit: {token_count} tokens (limit: {limit} tokens). "
                f"Text length: {len(v)} characters."
            )
        return v


class EmbeddingResponse(BaseModel):
    """Embedding response."""
    embedding: List[float]
    input_tokens: int = Field(alias="inputTokens")

    model_config = ConfigDict(populate_by_name=True)