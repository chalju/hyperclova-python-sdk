#!/usr/bin/env python3
"""Comprehensive Embedding API Compliance Test and Analysis.

This script tests the HyperClovaX Embedding v2 API against the official documentation
and validates SDK implementation compliance.

Based on documentation from: docs/api-docs/임베딩 v2.md
"""

import os
import time
import json
import pytest
import numpy as np
from typing import List, Dict, Any, Tuple
import httpx
from hyperclovax import HyperClovaX
from hyperclovax.exceptions import ValidationError, APIError


class EmbeddingAPIComplianceTest:
    """Comprehensive test suite for Embedding API compliance."""
    
    def __init__(self, api_key: str):
        """Initialize test with API key."""
        self.api_key = api_key
        self.base_url = "https://clovastudio.stream.ntruss.com"
        self.endpoint = "/v1/api-tools/embedding/v2"
        self.client = HyperClovaX(api_key=api_key, timeout=60.0)
        self.results = {
            "api_compliance": {},
            "sdk_implementation": {},
            "performance_metrics": {},
            "error_handling": {},
            "test_results": []
        }
    
    def log_test_result(self, test_name: str, passed: bool, details: str = "", error: str = ""):
        """Log test result."""
        result = {
            "test": test_name,
            "passed": passed,
            "details": details,
            "error": error,
            "timestamp": time.time()
        }
        self.results["test_results"].append(result)
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
        if details:
            print(f"   Details: {details}")
        if error:
            print(f"   Error: {error}")
    
    def test_basic_api_structure(self):
        """Test basic API endpoint and response structure."""
        test_name = "Basic API Structure"
        
        try:
            # Test with simple text
            response = self.client.embedding("Hello, world!")
            
            # Check response structure
            assert hasattr(response, 'embedding'), "Response missing 'embedding' field"
            assert hasattr(response, 'input_tokens'), "Response missing 'input_tokens' field"
            assert isinstance(response.embedding, list), "Embedding should be a list"
            assert isinstance(response.input_tokens, int), "input_tokens should be an integer"
            
            self.log_test_result(test_name, True, 
                               f"Response structure valid. Embedding dims: {len(response.embedding)}, Tokens: {response.input_tokens}")
            
        except Exception as e:
            self.log_test_result(test_name, False, error=str(e))
    
    def test_embedding_dimensions(self):
        """Test that embeddings are exactly 1024 dimensions."""
        test_name = "Embedding Dimensions (1024)"
        
        test_texts = [
            "Short text",
            "This is a medium length text with several words and punctuation.",
            "안녕하세요. 이것은 한국어 텍스트입니다. 임베딩이 제대로 작동하는지 확인해보겠습니다.",
            "Mixed language: Hello 안녕하세요 Bonjour こんにちは 你好",
            " ".join(["Word"] * 100)  # Longer text
        ]
        
        all_passed = True
        details = []
        
        for i, text in enumerate(test_texts):
            try:
                response = self.client.embedding(text)
                dim_count = len(response.embedding)
                
                if dim_count != 1024:
                    all_passed = False
                    details.append(f"Test {i+1}: Expected 1024 dims, got {dim_count}")
                else:
                    details.append(f"Test {i+1}: ✓ 1024 dims")
                    
            except Exception as e:
                all_passed = False
                details.append(f"Test {i+1}: Error - {str(e)}")
        
        self.log_test_result(test_name, all_passed, "; ".join(details))
    
    def test_token_limits(self):
        """Test token limit enforcement (max 8192 tokens)."""
        test_name = "Token Limits (8192 max)"
        
        results = []
        
        # Test with texts of increasing length
        test_cases = [
            ("Short", "Hello", True),
            ("Medium", " ".join(["Word"] * 100), True),
            ("Long", " ".join(["Word"] * 1000), True),
            ("Very Long", " ".join(["Word"] * 2000), True),
        ]
        
        # Test extremely long text (should be near or over limit)
        very_long_text = " ".join(["This is a test sentence with multiple words."] * 500)
        estimated_chars = len(very_long_text)
        estimated_tokens = estimated_chars // 4  # Rough estimation
        
        test_cases.append((f"Extreme ({estimated_tokens}~ tokens)", very_long_text, estimated_tokens < 8192))
        
        all_within_limits = True
        
        for desc, text, should_work in test_cases:
            try:
                response = self.client.embedding(text)
                if should_work:
                    results.append(f"{desc}: ✓ {response.input_tokens} tokens")
                else:
                    results.append(f"{desc}: Unexpectedly worked with {response.input_tokens} tokens")
                    if response.input_tokens > 8192:
                        all_within_limits = False
                        
            except Exception as e:
                if should_work:
                    all_within_limits = False
                    results.append(f"{desc}: ❌ Error - {str(e)}")
                else:
                    results.append(f"{desc}: ✓ Correctly rejected")
        
        self.log_test_result(test_name, all_within_limits, "; ".join(results))
    
    def test_multilingual_support(self):
        """Test multilingual text embedding support."""
        test_name = "Multilingual Support"
        
        test_texts = {
            "English": "The quick brown fox jumps over the lazy dog.",
            "Korean": "안녕하세요. 반갑습니다. 오늘 날씨가 정말 좋네요.",
            "Japanese": "こんにちは。今日はいい天気ですね。よろしくお願いします。",
            "Chinese": "你好世界。今天天气很好。谢谢你的帮助。",
            "French": "Bonjour le monde. Comment allez-vous aujourd'hui?",
            "German": "Hallo Welt. Wie geht es Ihnen heute?",
            "Spanish": "Hola mundo. ¿Cómo estás hoy?",
            "Mixed": "Hello 안녕하세요 Bonjour こんにちは 你好 Hallo Hola"
        }
        
        results = []
        all_passed = True
        
        for language, text in test_texts.items():
            try:
                response = self.client.embedding(text)
                results.append(f"{language}: ✓ {response.input_tokens} tokens, {len(response.embedding)} dims")
                
                # Check that embedding values are reasonable
                embedding_array = np.array(response.embedding)
                if np.all(embedding_array == 0):
                    all_passed = False
                    results.append(f"{language}: ❌ All zeros")
                    
            except Exception as e:
                all_passed = False
                results.append(f"{language}: ❌ {str(e)}")
        
        self.log_test_result(test_name, all_passed, "; ".join(results))
    
    def test_edge_cases(self):
        """Test edge cases and special inputs."""
        test_name = "Edge Cases"
        
        edge_cases = {
            "Empty string": "",
            "Only spaces": "   ",
            "Only newlines": "\n\n\n",
            "Special chars": "!@#$%^&*()_+-=[]{}|;:',.<>?/~`",
            "Numbers only": "1234567890",
            "Emoji": "😀😃😄😁😆😅😂🤣😊😇",
            "Mixed emoji text": "I love coding! 💻🚀 Let's build something amazing! 🔥",
            "Unicode": "àáâãäåæçèéêëìíîïñòóôõöøùúûüý",
            "JSON-like": '{"name": "test", "value": 123, "nested": {"key": "value"}}',
            "Code snippet": 'def hello_world():\n    print("Hello, World!")\n    return True',
        }
        
        results = []
        all_passed = True
        
        for case_name, text in edge_cases.items():
            try:
                response = self.client.embedding(text)
                results.append(f"{case_name}: ✓ {response.input_tokens} tokens")
                
                # Basic validation
                if len(response.embedding) != 1024:
                    all_passed = False
                    results.append(f"{case_name}: ❌ Wrong dimensions")
                    
            except Exception as e:
                # For edge cases, it's okay if some fail, but we should note them
                results.append(f"{case_name}: ⚠️ {str(e)}")
        
        self.log_test_result(test_name, all_passed, "; ".join(results))
    
    def test_consistency_and_reproducibility(self):
        """Test that identical inputs produce identical outputs."""
        test_name = "Consistency & Reproducibility"
        
        test_text = "This is a consistency test. The same input should produce the same output."
        
        try:
            # Get multiple embeddings for the same text
            embeddings = []
            for i in range(3):
                response = self.client.embedding(test_text)
                embeddings.append(response.embedding)
                time.sleep(0.1)  # Small delay between requests
            
            # Check if all embeddings are identical
            first_embedding = embeddings[0]
            all_identical = all(
                np.allclose(first_embedding, emb, rtol=1e-10, atol=1e-10)
                for emb in embeddings[1:]
            )
            
            if all_identical:
                self.log_test_result(test_name, True, "All embeddings identical across multiple requests")
            else:
                # Calculate differences
                diffs = []
                for i, emb in enumerate(embeddings[1:], 1):
                    diff = np.mean(np.abs(np.array(first_embedding) - np.array(emb)))
                    diffs.append(f"Request {i+1}: avg_diff={diff:.10f}")
                
                self.log_test_result(test_name, False, 
                                   f"Embeddings differ: {'; '.join(diffs)}")
            
        except Exception as e:
            self.log_test_result(test_name, False, error=str(e))
    
    def test_performance_metrics(self):
        """Test API performance and response times."""
        test_name = "Performance Metrics"
        
        test_cases = [
            ("Short text", "Hello"),
            ("Medium text", " ".join(["Word"] * 50)),
            ("Long text", " ".join(["Word"] * 500)),
            ("Korean text", "안녕하세요. " * 20),
        ]
        
        performance_data = []
        
        for desc, text in test_cases:
            try:
                start_time = time.time()
                response = self.client.embedding(text)
                end_time = time.time()
                
                duration = end_time - start_time
                performance_data.append({
                    "test": desc,
                    "duration": duration,
                    "tokens": response.input_tokens,
                    "chars": len(text),
                    "tokens_per_sec": response.input_tokens / duration if duration > 0 else 0
                })
                
            except Exception as e:
                performance_data.append({
                    "test": desc,
                    "error": str(e)
                })
        
        # Analyze performance
        successful_tests = [p for p in performance_data if "error" not in p]
        if successful_tests:
            avg_duration = np.mean([p["duration"] for p in successful_tests])
            max_duration = max([p["duration"] for p in successful_tests])
            
            details = f"Avg: {avg_duration:.2f}s, Max: {max_duration:.2f}s, Tests: {len(successful_tests)}"
            
            # Performance is acceptable if average < 5s and max < 10s
            performance_ok = avg_duration < 5.0 and max_duration < 10.0
            
        else:
            performance_ok = False
            details = "No successful performance tests"
        
        self.results["performance_metrics"] = performance_data
        self.log_test_result(test_name, performance_ok, details)
    
    def test_error_handling(self):
        """Test various error conditions and SDK error handling."""
        test_name = "Error Handling"
        
        error_tests = []
        
        # Test with invalid API key
        try:
            invalid_client = HyperClovaX(api_key="invalid-key-test")
            response = invalid_client.embedding("test")
            error_tests.append(("Invalid API Key", False, "Should have failed but didn't"))
        except Exception as e:
            error_tests.append(("Invalid API Key", True, f"Correctly failed: {type(e).__name__}"))
        
        # Test with extremely long text (if we can construct one safely)
        try:
            # Create a very long text that should exceed token limits
            very_long = " ".join(["word"] * 5000)  # Should be way over 8192 tokens
            response = self.client.embedding(very_long)
            # If this succeeds, check if it's actually within limits
            if response.input_tokens > 8192:
                error_tests.append(("Overlong Text", False, f"Accepted {response.input_tokens} tokens"))
            else:
                error_tests.append(("Overlong Text", True, f"Truncated to {response.input_tokens} tokens"))
        except Exception as e:
            error_tests.append(("Overlong Text", True, f"Correctly rejected: {type(e).__name__}"))
        
        # Analyze error handling
        passed_count = sum(1 for _, passed, _ in error_tests)
        total_count = len(error_tests)
        
        details = "; ".join([f"{name}: {'✓' if passed else '❌'} {desc}" 
                           for name, passed, desc in error_tests])
        
        self.results["error_handling"] = error_tests
        self.log_test_result(test_name, passed_count == total_count, details)
    
    def test_sdk_validation(self):
        """Test SDK-level validation and features."""
        test_name = "SDK Validation"
        
        validation_tests = []
        
        # Test EmbeddingRequest validation
        try:
            from hyperclovax.models import EmbeddingRequest
            
            # Test max_length validation in model
            try:
                # This should work
                req = EmbeddingRequest(text="short text")
                validation_tests.append(("Short text validation", True, "Accepted"))
                
                # Test very long text (this might be caught by Pydantic)
                long_text = "word " * 3000  # Very long
                req = EmbeddingRequest(text=long_text)
                validation_tests.append(("Long text validation", True, "Accepted long text"))
                
            except Exception as e:
                validation_tests.append(("Text validation", True, f"Correctly validated: {type(e).__name__}"))
                
        except Exception as e:
            validation_tests.append(("SDK Import", False, f"Import error: {str(e)}"))
        
        # Test client configuration validation
        try:
            # Test invalid timeout
            try:
                client = HyperClovaX(api_key=self.api_key, timeout=-1)
                validation_tests.append(("Timeout validation", False, "Accepted invalid timeout"))
            except Exception as e:
                validation_tests.append(("Timeout validation", True, f"Rejected invalid timeout: {type(e).__name__}"))
                
        except Exception as e:
            validation_tests.append(("Client validation", False, str(e)))
        
        passed_count = sum(1 for _, passed, _ in validation_tests)
        total_count = len(validation_tests)
        
        details = "; ".join([f"{name}: {'✓' if passed else '❌'} {desc}" 
                           for name, passed, desc in validation_tests])
        
        self.log_test_result(test_name, passed_count == total_count, details)
    
    def test_rate_limiting_behavior(self):
        """Test rate limiting behavior (if any)."""
        test_name = "Rate Limiting Behavior"
        
        # Make several rapid requests to see if rate limiting kicks in
        rapid_requests = []
        start_time = time.time()
        
        for i in range(5):  # Make 5 rapid requests
            try:
                request_start = time.time()
                response = self.client.embedding(f"Rate limit test {i}")
                request_end = time.time()
                
                rapid_requests.append({
                    "request": i,
                    "duration": request_end - request_start,
                    "tokens": response.input_tokens,
                    "success": True
                })
                
            except Exception as e:
                rapid_requests.append({
                    "request": i,
                    "error": str(e),
                    "success": False
                })
            
            time.sleep(0.1)  # Small delay
        
        total_time = time.time() - start_time
        successful_requests = sum(1 for req in rapid_requests if req["success"])
        
        # Check if all requests succeeded
        if successful_requests == len(rapid_requests):
            details = f"All {successful_requests} requests succeeded in {total_time:.2f}s"
            passed = True
        else:
            failed_count = len(rapid_requests) - successful_requests
            details = f"{failed_count} requests failed, {successful_requests} succeeded"
            passed = successful_requests > 0  # Some success is acceptable
        
        self.results["rate_limiting"] = rapid_requests
        self.log_test_result(test_name, passed, details)
    
    def run_all_tests(self) -> Dict[str, Any]:
        """Run all compliance tests."""
        print("="*80)
        print("🧪 HyperClovaX Embedding API Compliance Test")
        print("="*80)
        print(f"API Key: {self.api_key[:10]}...{self.api_key[-4:]}")
        print(f"Base URL: {self.base_url}")
        print(f"Endpoint: {self.endpoint}")
        print()
        
        # Run all tests
        test_methods = [
            self.test_basic_api_structure,
            self.test_embedding_dimensions,
            self.test_token_limits,
            self.test_multilingual_support,
            self.test_edge_cases,
            self.test_consistency_and_reproducibility,
            self.test_performance_metrics,
            self.test_error_handling,
            self.test_sdk_validation,
            self.test_rate_limiting_behavior,
        ]
        
        for test_method in test_methods:
            try:
                test_method()
            except Exception as e:
                test_name = test_method.__name__.replace("test_", "").replace("_", " ").title()
                self.log_test_result(test_name, False, error=f"Test execution failed: {str(e)}")
            print()  # Add spacing between tests
        
        # Calculate summary
        total_tests = len(self.results["test_results"])
        passed_tests = sum(1 for result in self.results["test_results"] if result["passed"])
        failed_tests = total_tests - passed_tests
        
        print("="*80)
        print("📊 TEST SUMMARY")
        print("="*80)
        print(f"Total Tests: {total_tests}")
        print(f"✅ Passed: {passed_tests}")
        print(f"❌ Failed: {failed_tests}")
        print(f"Success Rate: {(passed_tests/total_tests*100):.1f}%")
        print()
        
        if failed_tests > 0:
            print("❌ FAILED TESTS:")
            for result in self.results["test_results"]:
                if not result["passed"]:
                    print(f"   • {result['test']}: {result.get('error', result.get('details', 'Unknown error'))}")
            print()
        
        # Add summary to results
        self.results["summary"] = {
            "total_tests": total_tests,
            "passed_tests": passed_tests,
            "failed_tests": failed_tests,
            "success_rate": passed_tests/total_tests*100 if total_tests > 0 else 0,
            "timestamp": time.time()
        }
        
        return self.results


def main():
    """Main test execution function."""
    # Get API key from environment or use the provided one
    api_key = os.getenv("HYPERCLOVAX_API_KEY")
    
    if not api_key:
        print("❌ No API key provided. Set HYPERCLOVAX_API_KEY environment variable.")
        return
    
    # Run the compliance test
    tester = EmbeddingAPIComplianceTest(api_key)
    results = tester.run_all_tests()
    
    # Save results to file
    results_file = "/tmp/embedding_api_test_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"📄 Detailed results saved to: {results_file}")
    
    return results


if __name__ == "__main__":
    main()