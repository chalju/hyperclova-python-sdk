"""Advanced feature examples for HyperClovaX SDK."""

import json
from hyperclovax import (
    HyperClovaX, Model, Message, Role, ThinkingEffort,
    Tool, Function, FunctionParameter, ResponseFormat
)


def example_function_calling():
    """Example of function calling."""
    print("=== Function Calling Example ===")
    
    client = HyperClovaX()
    
    # Define available functions
    weather_tool = Tool(
        type="function",
        function=Function(
            name="get_weather",
            description="Get the current weather for a location",
            parameters=FunctionParameter(
                type="object",
                properties={
                    "location": {
                        "type": "string",
                        "description": "City name, e.g., Seoul, Tokyo, New York"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit"
                    },
                    "date": {
                        "type": "string",
                        "description": "Date in YYYY-MM-DD format"
                    }
                },
                required=["location"]
            )
        )
    )
    
    calculator_tool = Tool(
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
    
    # Step 1: Ask a question that requires function calling
    messages = [
        Message(role=Role.USER, content="What's the weather like in Seoul tomorrow?")
    ]
    
    response = client.chat_completion(
        model=Model.HCX_005,  # HCX-005 supports function calling
        messages=messages,
        tools=[weather_tool, calculator_tool],
        tool_choice="auto",  # Let model decide which tool to use
        max_tokens=1024
    )
    
    print(f"Model response: {response.message}")
    
    if response.message.tool_calls:
        # Model wants to call a function
        tool_call = response.message.tool_calls[0]
        print(f"\nFunction to call: {tool_call['function']['name']}")
        print(f"Arguments: {tool_call['function']['arguments']}")
        
        # Step 2: Execute the function (simulated)
        function_result = {
            "location": "Seoul",
            "temperature": "18°C",
            "conditions": "Partly cloudy",
            "date": "tomorrow"
        }
        
        # Step 3: Send function result back to model
        messages.extend([
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=response.message.tool_calls
            ),
            Message(
                role=Role.TOOL,
                content=json.dumps(function_result),
                tool_call_id=tool_call["id"]
            )
        ])
        
        final_response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            max_tokens=200,
            temperature=0.3
        )
        
        print(f"\nFinal response: {final_response.message.content}")


def example_structured_output():
    """Example of structured output."""
    print("\n=== Structured Output Example ===")
    
    client = HyperClovaX()
    
    # Define the output schema
    schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Person's full name"
            },
            "age": {
                "type": "integer",
                "description": "Person's age",
                "minimum": 0,
                "maximum": 150
            },
            "email": {
                "type": "string",
                "format": "email",
                "description": "Email address"
            },
            "skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of skills"
            },
            "experience": {
                "type": "object",
                "properties": {
                    "years": {"type": "integer"},
                    "companies": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": ["years"]
            }
        },
        "required": ["name", "age", "email"]
    }
    
    messages = [
        Message(
            role=Role.USER,
            content="""Extract the following information:
            John Smith is a 28-year-old software engineer. His email is john.smith@example.com.
            He has skills in Python, JavaScript, and Machine Learning.
            He has 5 years of experience and worked at TechCorp and DataSystems."""
        )
    ]
    
    response = client.chat_completion(
        model=Model.HCX_007,  # Only HCX-007 supports structured output
        messages=messages,
        response_format=ResponseFormat(type="json_schema", schema=schema),
        thinking_effort=ThinkingEffort.NONE,  # Must be none for structured output
        max_completion_tokens=500,
        temperature=0.1
    )
    
    # Parse the structured response
    structured_data = json.loads(response.message.content)
    
    print("Extracted data:")
    print(json.dumps(structured_data, indent=2))


def example_complex_structured_output():
    """Example of complex structured output with nested objects."""
    print("\n=== Complex Structured Output Example ===")
    
    client = HyperClovaX()
    
    # Define a complex schema for a product catalog
    schema = {
        "type": "object",
        "properties": {
            "products": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "price": {"type": "number", "minimum": 0},
                        "currency": {"type": "string", "enum": ["USD", "EUR", "KRW", "JPY"]},
                        "in_stock": {"type": "boolean"},
                        "categories": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "specifications": {
                            "type": "object",
                            "properties": {
                                "weight": {"type": "number"},
                                "dimensions": {
                                    "type": "object",
                                    "properties": {
                                        "length": {"type": "number"},
                                        "width": {"type": "number"},
                                        "height": {"type": "number"}
                                    }
                                },
                                "color": {"type": "string"}
                            }
                        }
                    },
                    "required": ["id", "name", "price", "currency"]
                },
                "minItems": 1,
                "maxItems": 10
            },
            "total_value": {"type": "number"},
            "last_updated": {
                "type": "string",
                "format": "date"
            }
        },
        "required": ["products"]
    }
    
    messages = [
        Message(
            role=Role.USER,
            content="""Extract product information:
            1. Laptop Model X1 - $1299 USD, in stock, Electronics/Computers, 
               weight 1.5kg, dimensions 30x20x2cm, silver color
            2. Wireless Mouse M2 - $29 USD, in stock, Electronics/Accessories,
               weight 0.1kg, black color
            Last updated: 2024-03-15"""
        )
    ]
    
    response = client.chat_completion(
        model=Model.HCX_007,
        messages=messages,
        response_format=ResponseFormat(type="json_schema", schema=schema),
        thinking_effort=ThinkingEffort.NONE,
        max_completion_tokens=1000,
        temperature=0.1
    )
    
    structured_data = json.loads(response.message.content)
    
    print("Product catalog:")
    print(json.dumps(structured_data, indent=2))


def example_forced_function_call():
    """Example of forcing a specific function call."""
    print("\n=== Forced Function Call Example ===")
    
    client = HyperClovaX()
    
    # Define a translation function
    translate_tool = Tool(
        type="function",
        function=Function(
            name="translate",
            description="Translate text between languages",
            parameters=FunctionParameter(
                type="object",
                properties={
                    "text": {"type": "string", "description": "Text to translate"},
                    "source_language": {"type": "string", "description": "Source language code"},
                    "target_language": {"type": "string", "description": "Target language code"}
                },
                required=["text", "target_language"]
            )
        )
    )
    
    messages = [
        Message(role=Role.USER, content="안녕하세요")  # Korean greeting
    ]
    
    # Force the model to use the translate function
    response = client.chat_completion(
        model=Model.HCX_005,
        messages=messages,
        tools=[translate_tool],
        tool_choice={
            "type": "function",
            "function": {"name": "translate"}
        },
        max_tokens=1024
    )
    
    if response.message.tool_calls:
        tool_call = response.message.tool_calls[0]
        print(f"Function: {tool_call['function']['name']}")
        print(f"Arguments: {json.dumps(tool_call['function']['arguments'], indent=2)}")


def example_multiple_function_calls():
    """Example showing multiple function calls in sequence."""
    print("\n=== Multiple Function Calls Example ===")
    
    client = HyperClovaX()
    
    # Define multiple tools
    search_tool = Tool(
        type="function",
        function=Function(
            name="search_web",
            description="Search the web for information",
            parameters=FunctionParameter(
                type="object",
                properties={
                    "query": {"type": "string", "description": "Search query"},
                    "num_results": {"type": "integer", "minimum": 1, "maximum": 10}
                },
                required=["query"]
            )
        )
    )
    
    summarize_tool = Tool(
        type="function",
        function=Function(
            name="summarize_text",
            description="Summarize a long text",
            parameters=FunctionParameter(
                type="object",
                properties={
                    "text": {"type": "string", "description": "Text to summarize"},
                    "max_length": {"type": "integer", "description": "Maximum summary length"}
                },
                required=["text"]
            )
        )
    )
    
    messages = [
        Message(
            role=Role.USER,
            content="Search for information about HyperClovaX and summarize it"
        )
    ]
    
    # First call - model decides to search
    response1 = client.chat_completion(
        model=Model.HCX_005,
        messages=messages,
        tools=[search_tool, summarize_tool],
        tool_choice="auto",
        max_tokens=1024
    )
    
    print("Step 1: Initial response")
    if response1.message.tool_calls:
        print(f"  Function: {response1.message.tool_calls[0]['function']['name']}")
        
        # Simulate search results
        search_results = "HyperClovaX is an advanced language model developed by NAVER..."
        
        # Continue conversation with search results
        messages.extend([
            Message(role=Role.ASSISTANT, content="", tool_calls=response1.message.tool_calls),
            Message(
                role=Role.TOOL,
                content=search_results,
                tool_call_id=response1.message.tool_calls[0]["id"]
            )
        ])
        
        # Model might now decide to summarize
        response2 = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            tools=[search_tool, summarize_tool],
            tool_choice="auto",
            max_tokens=1024
        )
        
        print("Step 2: After search results")
        if response2.message.tool_calls:
            print(f"  Function: {response2.message.tool_calls[0]['function']['name']}")
        else:
            print(f"  Final answer: {response2.message.content}")


if __name__ == "__main__":
    import os
    
    if not os.getenv("HYPERCLOVAX_API_KEY"):
        print("Please set HYPERCLOVAX_API_KEY environment variable")
        exit(1)
    
    try:
        example_function_calling()
        example_structured_output()
        example_complex_structured_output()
        example_forced_function_call()
        example_multiple_function_calls()
    except Exception as e:
        print(f"Error: {e}")