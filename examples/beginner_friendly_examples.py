#!/usr/bin/env python3
"""
Beginner-Friendly Examples for HyperClovaX SDK

This script demonstrates the improved junior developer usability features
including helper methods, comprehensive error handling, and debug utilities.

Run this script to see the SDK improvements in action.
Note: You'll need to set your HYPERCLOVAX_API_KEY environment variable.
"""

import os
import sys

# Add the SDK to the Python path if running directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def main():
    """Demonstrate the improved SDK features for junior developers."""
    print("🚀 HyperClovaX SDK - Beginner-Friendly Features Demo")
    print("=" * 60)
    
    # Import the SDK with debug utilities
    try:
        from hyperclovax import HyperClovaX, enable_debug, DebugLogger
        from hyperclovax import ValidationError, ModelNotSupportedError, AuthenticationError
    except ImportError as e:
        print(f"❌ Failed to import HyperClovaX SDK: {e}")
        print("Make sure you're running from the correct directory!")
        return
    
    # Demo 1: Comprehensive Error Messages
    print("\n📚 Demo 1: Helpful Error Messages")
    print("-" * 40)
    
    try:
        # This should fail with a helpful error message
        client = HyperClovaX(api_key="")
    except AuthenticationError as e:
        print("✅ Caught authentication error:")
        print(f"   Error: {e}")
        print("   Suggestions:")
        for i, suggestion in enumerate(e.suggestions[:3], 1):
            print(f"   {i}. {suggestion}")
    
    # Demo 2: Debug Logging
    print("\n🔍 Demo 2: Debug Logging Features")
    print("-" * 40)
    
    # Enable global debug logging
    enable_debug("INFO")
    print("✅ Enabled global debug logging")
    
    # Create a custom debug logger
    debug = DebugLogger(level="DEBUG", show_timestamps=False)
    debug.info("Custom debug logger created")
    
    # Demonstrate logging features
    debug.add_tokens(1500, "example_request")
    debug.show_token_summary()
    
    # Demo timing
    with debug.timer("example_operation"):
        import time
        time.sleep(0.1)  # Simulate work
    
    # Demo 3: Model Information Helper
    print("\n🤖 Demo 3: Model Information Helper")
    print("-" * 40)
    
    # Check if we have an API key for live demo
    api_key = os.getenv("HYPERCLOVAX_API_KEY")
    if not api_key:
        print("⚠️  No API key found. Set HYPERCLOVAX_API_KEY to run live examples.")
        print("   Showing model info without API calls...")
        
        # We can still show model info without a real client
        try:
            # This will fail but show the improved error handling
            temp_client = HyperClovaX(api_key="fake_key_for_demo")
            models = temp_client.list_available_models()
            
            print("📋 Available Models:")
            for model in models:
                print(f"   • {model['model']}: {model['description']}")
                print(f"     Features: {', '.join(model['features'])}")
        except Exception as e:
            print(f"   Note: Would show model info with valid API key")
        
    else:
        print("✅ API key found! Running live examples...")
        
        try:
            # Demo 4: Simple Helper Methods
            print("\n🎯 Demo 4: Simple Helper Methods")
            print("-" * 40)
            
            client = HyperClovaX()
            
            # Show available models
            models = client.list_available_models()
            print("📋 Available Models:")
            for model in models[:2]:  # Show first 2 models
                print(f"   • {model['model']}: {model['description']}")
            
            # Demo simple chat helper
            print("\n💬 Testing simple_chat helper:")
            try:
                response = client.simple_chat(
                    "Say 'Hello' in a friendly way!", 
                    model="hcx-005", 
                    temperature=0.7
                )
                print(f"   Response: {response[:100]}...")
            except Exception as e:
                print(f"   Error during chat: {e}")
                if hasattr(e, 'suggestions'):
                    print(f"   Suggestion: {e.suggestions[0] if e.suggestions else 'Check your API key'}")
            
            # Demo token estimation
            print("\n🔢 Token Estimation Helper:")
            test_text = "This is a sample text for token estimation."
            estimated_tokens = client.estimate_tokens(test_text)
            print(f"   Text: '{test_text}'")
            print(f"   Estimated tokens: {estimated_tokens}")
            
            # Demo model feature checking
            print("\n🔍 Model Feature Checking:")
            hcx007_info = client.get_model_info("hcx-007")
            print(f"   HCX-007 supports thinking: {hcx007_info['supports_thinking']}")
            print(f"   HCX-007 supports structured output: {hcx007_info['supports_structured_output']}")
            
        except Exception as e:
            print(f"❌ Error during live demo: {e}")
            if hasattr(e, 'suggestions'):
                print("💡 Suggestions:")
                for suggestion in e.suggestions[:3]:
                    print(f"   • {suggestion}")
    
    # Demo 5: Advanced Error Handling Examples
    print("\n⚠️  Demo 5: Advanced Error Handling")
    print("-" * 40)
    
    if api_key:
        try:
            client = HyperClovaX()
            
            # Try to use thinking mode with a model that doesn't support it
            print("   Testing model capability validation...")
            try:
                client.chat_completion(
                    model="hcx-005",  # This model doesn't support thinking
                    messages=[{"role": "user", "content": "Test"}],
                    thinking_effort="high"  # This should fail
                )
            except ModelNotSupportedError as e:
                print(f"   ✅ Caught model capability error: {e}")
                print(f"   💡 Suggestion: {e.suggestions[0]}")
            
            # Try invalid parameter combination
            print("   Testing parameter validation...")
            try:
                client.chat_completion(
                    model="hcx-005",
                    messages=[]  # Empty messages should fail
                )
            except ValidationError as e:
                print(f"   ✅ Caught validation error: {e}")
                print(f"   💡 Suggestion: {e.suggestions[0]}")
                
        except Exception as e:
            print(f"   Unexpected error: {e}")
    
    print("\n🎉 Demo Complete!")
    print("=" * 60)
    print("The HyperClovaX SDK now includes:")
    print("✅ Comprehensive docstrings with examples")
    print("✅ Helpful error messages with suggestions")
    print("✅ Debug logging and performance monitoring")
    print("✅ Helper methods for common tasks")
    print("✅ Model capability checking")
    print("✅ Token estimation utilities")
    print("✅ Enhanced validation with clear feedback")
    print("\nHappy coding! 🐍✨")


if __name__ == "__main__":
    main()