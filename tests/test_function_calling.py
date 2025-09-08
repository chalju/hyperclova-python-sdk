"""Tests for Function Calling feature."""

import pytest
import json
from hyperclovax import (
    HyperClovaX, Model, Message, Role,
    Tool, Function, FunctionParameter
)


class TestFunctionCalling:
    """Test function calling functionality."""
    
    def test_basic_function_calling(self, client):
        """Test basic function calling."""
        # Define a weather function
        weather_function = Tool(
            type="function",
            function=Function(
                name="get_weather",
                description="Get the weather for a location",
                parameters=FunctionParameter(
                    type="object",
                    properties={
                        "location": {
                            "type": "string",
                            "description": "City name"
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit"
                        }
                    },
                    required=["location"]
                )
            )
        )
        
        messages = [
            Message(role=Role.USER, content="What's the weather in Seoul?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,  # HCX-005 supports function calling
            messages=messages,
            tools=[weather_function],
            tool_choice="auto",
            max_tokens=1024
        )
        
        # Check if function was called
        if response.message.tool_calls:
            assert len(response.message.tool_calls) > 0
            tool_call = response.message.tool_calls[0]
            assert tool_call["function"]["name"] == "get_weather"
            assert "location" in tool_call["function"]["arguments"]
            assert "seoul" in str(tool_call["function"]["arguments"]).lower()
            assert response.finish_reason == "tool_calls"
        else:
            # Model might provide direct answer without calling function
            assert response.message.content
    
    def test_multiple_functions(self, client):
        """Test with multiple available functions."""
        # Define multiple functions
        weather_function = Tool(
            type="function",
            function=Function(
                name="get_weather",
                description="Get the weather for a location",
                parameters=FunctionParameter(
                    type="object",
                    properties={
                        "location": {"type": "string", "description": "City name"}
                    },
                    required=["location"]
                )
            )
        )
        
        time_function = Tool(
            type="function",
            function=Function(
                name="get_time",
                description="Get the current time in a location",
                parameters=FunctionParameter(
                    type="object",
                    properties={
                        "timezone": {"type": "string", "description": "Timezone name"}
                    },
                    required=["timezone"]
                )
            )
        )
        
        messages = [
            Message(role=Role.USER, content="What time is it in New York?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            tools=[weather_function, time_function],
            tool_choice="auto",
            max_tokens=1024
        )
        
        if response.message.tool_calls:
            tool_call = response.message.tool_calls[0]
            # Should call the time function, not weather
            assert tool_call["function"]["name"] == "get_time"
            assert response.finish_reason == "tool_calls"
    
    @pytest.mark.skip(reason="Forced function calling with specific function choice not supported by API (returns HTTP 400: Unsupported function)")
    def test_forced_function_call(self, client):
        """
        Test forcing a specific function call.
        
        Note: This feature is not supported by the HyperClovaX API. 
        The API only supports tool_choice="auto", tool_choice="none", and tool_choice=None.
        Attempting to force a specific function call with tool_choice={"type": "function", "function": {"name": "..."}}
        results in HTTP 400 error with message "Unsupported function".
        """
        calculator_function = Tool(
            type="function",
            function=Function(
                name="calculate",
                description="Perform mathematical calculations",
                parameters=FunctionParameter(
                    type="object",
                    properties={
                        "expression": {
                            "type": "string",
                            "description": "Mathematical expression to evaluate"
                        }
                    },
                    required=["expression"]
                )
            )
        )
        
        messages = [
            Message(role=Role.USER, content="Hello, how are you?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            tools=[calculator_function],
            tool_choice={
                "type": "function",
                "function": {"name": "calculate"}
            },
            max_tokens=1024
        )
        
        # Should force call the calculator function even for unrelated input
        if response.message.tool_calls:
            assert response.message.tool_calls[0]["function"]["name"] == "calculate"
            assert response.finish_reason == "tool_calls"
    
    def test_no_function_call(self, client):
        """Test with tool_choice='none' to prevent function calls."""
        weather_function = Tool(
            type="function",
            function=Function(
                name="get_weather",
                description="Get the weather for a location",
                parameters=FunctionParameter(
                    type="object",
                    properties={
                        "location": {"type": "string"}
                    },
                    required=["location"]
                )
            )
        )
        
        messages = [
            Message(role=Role.USER, content="What's the weather in Seoul?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            tools=[weather_function],
            tool_choice="none",
            max_tokens=200
        )
        
        # Should not call any function
        assert not response.message.tool_calls
        assert response.message.content
        assert response.finish_reason == "stop"
    
    def test_function_response_handling(self, client):
        """Test handling function execution results."""
        # First request with function definition
        search_function = Tool(
            type="function",
            function=Function(
                name="search_web",
                description="Search the web for information",
                parameters=FunctionParameter(
                    type="object",
                    properties={
                        "query": {"type": "string", "description": "Search query"}
                    },
                    required=["query"]
                )
            )
        )
        
        messages = [
            Message(role=Role.USER, content="Search for information about HyperClovaX")
        ]
        
        response1 = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            tools=[search_function],
            tool_choice="auto",
            max_tokens=1024
        )
        
        if response1.message.tool_calls:
            # Simulate function execution
            tool_call = response1.message.tool_calls[0]
            function_result = {
                "search_results": "HyperClovaX is an advanced LLM by NAVER"
            }
            
            # Send function result back
            messages_with_result = [
                messages[0],
                Message(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=response1.message.tool_calls
                ),
                Message(
                    role=Role.TOOL,
                    content=json.dumps(function_result),
                    tool_call_id=tool_call["id"]
                )
            ]
            
            response2 = client.chat_completion(
                model=Model.HCX_005,
                messages=messages_with_result,
                max_tokens=200
            )
            
            # Should provide final response using function result
            assert response2.message.content
            # finish_reason could be "stop" or "length" depending on response length
            assert response2.finish_reason in ["stop", "length"]
    
    def test_complex_function_parameters(self, client):
        """Test function with complex nested parameters."""
        booking_function = Tool(
            type="function",
            function=Function(
                name="book_flight",
                description="Book a flight ticket",
                parameters=FunctionParameter(
                    type="object",
                    properties={
                        "departure": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "date": {"type": "string", "format": "date"}
                            },
                            "required": ["city", "date"]
                        },
                        "arrival": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "date": {"type": "string", "format": "date"}
                            },
                            "required": ["city"]
                        },
                        "passengers": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "age": {"type": "integer"}
                                }
                            }
                        }
                    },
                    required=["departure", "arrival"]
                )
            )
        )
        
        messages = [
            Message(
                role=Role.USER,
                content="Book a flight from Seoul on March 15 to Tokyo for John Doe"
            )
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            tools=[booking_function],
            tool_choice="auto",
            max_tokens=1024
        )
        
        if response.message.tool_calls:
            tool_call = response.message.tool_calls[0]
            assert tool_call["function"]["name"] == "book_flight"
            args = tool_call["function"]["arguments"]
            assert "departure" in args
            assert "arrival" in args
            assert response.finish_reason == "tool_calls"