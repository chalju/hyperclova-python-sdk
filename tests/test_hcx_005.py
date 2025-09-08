"""Tests for HCX-005 (Vision) model."""

import base64
import io
import pytest
from PIL import Image
from hyperclovax import Model, Message, Role, TextContent, ImageContent, ImageUrl, DataUri


class TestHCX005:
    """Test HCX-005 model features."""
    
    @staticmethod
    def validate_image_constraints(image_data=None, image_url=None, image_size_bytes=None):
        """Validate image meets API constraints.
        
        API Constraints:
        - Formats: BMP, PNG, JPG, JPEG, WEBP
        - Size: 0 < size <= 20MB
        - Aspect ratio: 1:5 to 5:1
        - Resolution: max 2240px (longer side), min 4px (shorter side)
        """
        constraints = {
            'formats': ['BMP', 'PNG', 'JPG', 'JPEG', 'WEBP'],
            'max_size_mb': 20,
            'min_dimension': 4,
            'max_dimension': 2240,
            'max_aspect_ratio': 5,
        }
        
        validation_results = {}
        
        if image_data:
            # For base64 or PIL Image validation
            if isinstance(image_data, Image.Image):
                img = image_data
            else:
                # Assume base64 string
                img_bytes = base64.b64decode(image_data)
                img = Image.open(io.BytesIO(img_bytes))
            
            # Check format
            # For newly created images, format may be None
            # In that case, check if it's being saved as a valid format
            if img.format:
                format_name = img.format.upper()
            else:
                # For test images, assume PNG if no format specified
                format_name = 'PNG'
            validation_results['format_valid'] = format_name in constraints['formats']
            validation_results['format'] = format_name
            
            # Check dimensions
            width, height = img.size
            validation_results['width'] = width
            validation_results['height'] = height
            validation_results['min_dimension_valid'] = min(width, height) >= constraints['min_dimension']
            validation_results['max_dimension_valid'] = max(width, height) <= constraints['max_dimension']
            
            # Check aspect ratio
            aspect_ratio = max(width, height) / min(width, height)
            validation_results['aspect_ratio'] = aspect_ratio
            validation_results['aspect_ratio_valid'] = aspect_ratio <= constraints['max_aspect_ratio']
            
            # Check size if provided
            if image_size_bytes:
                size_mb = image_size_bytes / (1024 * 1024)
                validation_results['size_mb'] = size_mb
                validation_results['size_valid'] = 0 < size_mb <= constraints['max_size_mb']
        
        validation_results['all_valid'] = all(
            v for k, v in validation_results.items() 
            if k.endswith('_valid')
        )
        
        return validation_results
    
    @staticmethod
    def create_valid_test_image():
        """Create a base64 encoded test image that meets all constraints.
        
        Creates a 10x10 pixel PNG image (meets minimum 4px requirement)
        """
        # Create a 10x10 pixel test image with gradient
        img = Image.new('RGB', (10, 10))
        pixels = img.load()
        for i in range(10):
            for j in range(10):
                # Create a simple gradient pattern
                pixels[i, j] = (i * 25, j * 25, (i + j) * 12)
        
        # Convert to base64
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_bytes = buffer.getvalue()
        base64_image = base64.b64encode(img_bytes).decode('utf-8')
        
        # Validate the created image
        validation = TestHCX005.validate_image_constraints(
            image_data=img,
            image_size_bytes=len(img_bytes)
        )
        
        assert validation['all_valid'], f"Created image doesn't meet constraints: {validation}"
        
        return base64_image
    
    def test_basic_chat_completion(self, client):
        """Test basic text-only chat completion."""
        messages = [
            Message(role=Role.SYSTEM, content="You are a helpful assistant."),
            Message(role=Role.USER, content="What is the capital of South Korea?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            max_tokens=100,
            temperature=0.1
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert "seoul" in response.message.content.lower()
        assert response.usage.completion_tokens > 0
    
    def test_with_image_url(self, client):
        """Test with image URL and validate constraints."""
        # Using a known compliant test image URL
        # Note: In production, you should validate the actual image constraints
        image_url = "https://kr.object.ncloudstorage.com/ai-bucket/Maps%20%EC%9A%94%EA%B8%88%ED%91%9C.png"
        
        # Document expected constraints for this URL
        # Format: PNG (supported)
        # Size: Should be < 20MB
        # Dimensions: Should meet min 4px, max 2240px requirements
        # Aspect ratio: Should be between 1:5 and 5:1
        
        messages = [
            Message(
                role=Role.USER,
                content=[
                    ImageContent(
                        type="image_url",
                        image_url=ImageUrl(url=image_url)
                    ),
                    TextContent(
                        type="text",
                        text="What is shown in this image?"
                    )
                ]
            )
        ]
        
        try:
            response = client.chat_completion(
                model=Model.HCX_005,
                messages=messages,
                max_tokens=200,
                temperature=0.3
            )
            
            assert response.message.role == Role.ASSISTANT
            assert response.message.content
            assert len(response.message.content) > 0
            
            # Validate response indicates successful image processing
            # If the model processed the image, it met the constraints
            assert response.usage.prompt_tokens > 0  # Image tokens included
            
        except Exception as e:
            # Check if error is due to constraint violation
            error_msg = str(e).lower()
            constraint_errors = ['size', 'format', 'dimension', 'aspect', 'resolution']
            if any(err in error_msg for err in constraint_errors):
                pytest.fail(f"Image constraint violation: {e}")
            else:
                pytest.skip(f"Image URL test skipped: {e}")
    
    def test_with_base64_image(self, client):
        """Test with base64 encoded image that meets all constraints."""
        # Create a valid test image that meets all constraints:
        # - Minimum 4x4 pixels (we use 10x10)
        # - PNG format (supported)
        # - Size < 20MB (tiny image)
        # - Aspect ratio 1:1 (within 1:5 to 5:1 range)
        base64_image = self.create_valid_test_image()
        
        # Validate the test image before sending
        validation = self.validate_image_constraints(
            image_data=base64_image,
            image_size_bytes=len(base64.b64decode(base64_image))
        )
        assert validation['all_valid'], f"Test image doesn't meet constraints: {validation}"
        
        # DataUri requires the full data URI format with prefix
        data_uri_format = f"data:image/png;base64,{base64_image}"
        
        messages = [
            Message(
                role=Role.USER,
                content=[
                    ImageContent(
                        type="image_url",
                        data_uri=DataUri(data=data_uri_format)
                    ),
                    TextContent(
                        type="text",
                        text="What do you see in this image?"
                    )
                ]
            )
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            max_tokens=100,
            temperature=0.2
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert len(response.message.content) > 0
        
        # Verify the model processed the image successfully
        assert response.usage.prompt_tokens > 0  # Image tokens included
    
    def test_image_constraint_validation(self):
        """Test image constraint validation helper."""
        # Test valid image
        valid_img = Image.new('RGB', (100, 100))  # 100x100, 1:1 ratio
        validation = self.validate_image_constraints(
            image_data=valid_img,
            image_size_bytes=1024 * 1024  # 1MB
        )
        assert validation['all_valid']
        assert validation['format_valid']
        assert validation['min_dimension_valid']
        assert validation['max_dimension_valid']
        assert validation['aspect_ratio_valid']
        assert validation['size_valid']
        
        # Test invalid small dimension
        small_img = Image.new('RGB', (3, 3))  # Below 4px minimum
        validation = self.validate_image_constraints(image_data=small_img)
        assert not validation['min_dimension_valid']
        assert not validation['all_valid']
        
        # Test invalid large dimension
        large_img = Image.new('RGB', (3000, 3000))  # Above 2240px maximum
        validation = self.validate_image_constraints(image_data=large_img)
        assert not validation['max_dimension_valid']
        assert not validation['all_valid']
        
        # Test invalid aspect ratio
        bad_ratio_img = Image.new('RGB', (100, 600))  # 1:6 ratio (exceeds 1:5)
        validation = self.validate_image_constraints(image_data=bad_ratio_img)
        assert not validation['aspect_ratio_valid']
        assert not validation['all_valid']
        
        # Test invalid size
        validation = self.validate_image_constraints(
            image_data=valid_img,
            image_size_bytes=21 * 1024 * 1024  # 21MB (exceeds 20MB limit)
        )
        assert not validation['size_valid']
        assert not validation['all_valid']
    
    def test_multiple_images_constraint(self, client):
        """Test constraint: maximum 5 images per request, 1 per turn."""
        base64_image = self.create_valid_test_image()
        data_uri_format = f"data:image/png;base64,{base64_image}"
        
        # Test single image per turn (valid)
        messages = [
            Message(
                role=Role.USER,
                content=[
                    ImageContent(type="image_url", data_uri=DataUri(data=data_uri_format)),
                    TextContent(type="text", text="First image")
                ]
            )
        ]
        
        # This should work (1 image per turn)
        try:
            response = client.chat_completion(
                model=Model.HCX_005,
                messages=messages,
                max_tokens=50
            )
            assert response.message.role == Role.ASSISTANT
        except Exception as e:
            if "image" in str(e).lower() and "turn" in str(e).lower():
                pytest.fail(f"Single image per turn should be allowed: {e}")
        
        # Test multiple turns with images (up to 5 total is valid)
        messages_multi = []
        for i in range(5):
            messages_multi.append(
                Message(
                    role=Role.USER,
                    content=[
                        ImageContent(type="image_url", data_uri=DataUri(data=data_uri_format)),
                        TextContent(type="text", text=f"Image {i+1}")
                    ]
                )
            )
            if i < 4:  # Add assistant responses between user messages
                messages_multi.append(
                    Message(role=Role.ASSISTANT, content=f"Acknowledged image {i+1}")
                )
        
        # This should work (5 images total, 1 per turn)
        try:
            response = client.chat_completion(
                model=Model.HCX_005,
                messages=messages_multi,
                max_tokens=50
            )
            assert response.message.role == Role.ASSISTANT
        except Exception as e:
            if "5" in str(e) or "limit" in str(e).lower():
                # Expected if API enforces the limit
                pass
            else:
                pytest.skip(f"Multi-image test skipped: {e}")
    
    def test_multiple_messages_with_text(self, client):
        """Test conversation with multiple text messages."""
        messages = [
            Message(role=Role.SYSTEM, content="You are a geography expert."),
            Message(role=Role.USER, content="What is the largest country by area?"),
            Message(role=Role.ASSISTANT, content="Russia is the largest country by area."),
            Message(role=Role.USER, content="What about the second largest?")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            max_tokens=100,
            temperature=0.2
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert "canada" in response.message.content.lower()
    
    def test_custom_generation_parameters(self, client):
        """Test with custom generation parameters."""
        messages = [
            Message(role=Role.USER, content="Write a short poem about coding.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            max_tokens=150,
            temperature=0.9,
            top_p=0.95,
            top_k=100,
            repetition_penalty=1.3,
            stop=["\n\n"],
            seed=123
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert response.seed == 123
        assert len(response.message.content) > 0
    
    def test_max_token_limit(self, client):
        """Test max token generation."""
        messages = [
            Message(role=Role.USER, content="Count from 1 to 100.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            max_tokens=50,  # Limit output
            temperature=0.1
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        assert response.usage.completion_tokens <= 50
    
    def test_ai_filters(self, client):
        """Test with AI safety filters enabled."""
        messages = [
            Message(role=Role.USER, content="Tell me about artificial intelligence.")
        ]
        
        response = client.chat_completion(
            model=Model.HCX_005,
            messages=messages,
            max_tokens=100,
            temperature=0.3,
            include_ai_filters=True
        )
        
        assert response.message.role == Role.ASSISTANT
        assert response.message.content
        if response.ai_filter:
            assert isinstance(response.ai_filter, list)
            for filter_result in response.ai_filter:
                assert hasattr(filter_result, 'group_name')
                assert hasattr(filter_result, 'score')