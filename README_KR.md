# HyperClovaX SDK

NAVER Cloud Platform의 HyperClovaX LLM API를 위한 Python SDK

## 주요 기능

- 🤖 **다중 모델 지원**: HCX-007 (사고 모델), HCX-005 (비전), HCX-DASH-002 (경량형)
- 🧠 **사고(Thinking) 모드**: 설정 가능한 사고 수준으로 고급 추론 수행
- 👁️ **비전 기능**: HCX-005로 이미지 처리 및 분석
- 🔧 **함수 호출**: 향상된 기능을 위한 동적 함수 실행
- 📊 **구조화된 출력**: 사전 정의된 JSON 스키마로 응답 받기
- 🔢 **텍스트 임베딩**: 의미론적 검색을 위한 1024차원 벡터 생성
- 🌊 **스트리밍 지원**: 반응형 애플리케이션을 위한 실시간 토큰 스트리밍
- ⏱️ **속도 제한**: API 제한을 준수하는 내장 속도 제한기
- ⚡ **비동기 지원**: 동기 및 비동기 작업 모두 지원

## 설치

### 소스에서 설치 (개발용)

```bash
# 저장소 클론
git clone https://github.com/chalju/hyperclova-python-sdk.git
cd hyperclova-python-sdk

# uv로 설치
uv pip install -e .

# 또는 pip로 설치
pip install -e .
```

### PyPI에서 설치 (배포 시)

```bash
# uv 사용
uv add hyperclovax

# pip 사용
pip install hyperclovax
```

## 빠른 시작

```python
from hyperclovax import HyperClovaX, Model, Message, Role

# 클라이언트 초기화
client = HyperClovaX(api_key="your-api-key")  # 또는 HYPERCLOVAX_API_KEY 환경 변수 사용

# 간단한 채팅 완성
messages = [
    Message(role=Role.USER, content="안녕하세요, 어떻게 지내세요?")
]

response = client.chat_completion(
    model=Model.HCX_DASH_002,
    messages=messages,
    max_tokens=100
)

print(response.message.content)
```

## 모델 사양

**중요**: 모델명은 반드시 대문자로 사용해야 합니다 (`"HCX-005"`, `"HCX-007"`, `"HCX-DASH-002"`)

| 모델             | 최대 입력 | 최대 출력 | 기능                           |
| ---------------- | --------- | --------- | ------------------------------ |
| **HCX-007**      | 128,000   | 32,768    | 사고, 구조화된 출력, 함수 호출 |
| **HCX-005**      | 128,000   | 4,096     | 비전, 함수 호출                |
| **HCX-DASH-002** | 32,000    | 4,096     | 경량형, 빠른 응답              |
| **Embedding v2** | 8,192     | -         | 1024차원 벡터                  |

### 속도 제한

| 모델         | QPM | TPM    |
| ------------ | --- | ------ |
| HCX-007      | 60  | 60,000 |
| HCX-005      | 60  | 60,000 |
| HCX-DASH-002 | 90  | 80,000 |
| Embedding v2 | 60  | 40,000 |

## 사용 예제

### HCX-007과 사고(Thinking) 기능

```python
from hyperclovax import HyperClovaX, Model, ThinkingEffort, Message, Role

client = HyperClovaX()

messages = [
    Message(role=Role.USER, content="이 퍼즐을 풀어보세요: 농부가 17마리의 양을 가지고 있습니다. 9마리를 제외하고 모두 죽었습니다. 몇 마리가 남았나요?")
]

response = client.chat_completion(
    model=Model.HCX_007,
    messages=messages,
    thinking_effort=ThinkingEffort.MEDIUM,  # 옵션: NONE, LOW, MEDIUM, HIGH
    max_completion_tokens=10240,
    temperature=0.2
)

print(f"답변: {response.message.content}")
if hasattr(response.message, 'thinking_content'):
    print(f"사고 과정: {response.message.thinking_content}")
```

### HCX-005와 비전 기능

```python
from hyperclovax import HyperClovaX, Model, Message, Role, TextContent, ImageContent, ImageUrl

client = HyperClovaX()

messages = [
    Message(
        role=Role.USER,
        content=[
            ImageContent(
                type="image_url",
                image_url=ImageUrl(url="https://example.com/image.jpg")
            ),
            TextContent(
                type="text",
                text="이 이미지에 무엇이 있나요?"
            )
        ]
    )
]

response = client.chat_completion(
    model=Model.HCX_005,
    messages=messages,
    max_tokens=200
)

print(response.message.content)
```

### 함수 호출

```python
from hyperclovax import HyperClovaX, Model, Message, Role, Tool, Function, FunctionParameter

client = HyperClovaX()

# 함수 정의
weather_tool = Tool(
    type="function",
    function=Function(
        name="get_weather",
        description="특정 위치의 현재 날씨 정보 가져오기",
        parameters=FunctionParameter(
            type="object",
            properties={
                "location": {"type": "string", "description": "도시 이름"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            required=["location"]
        )
    )
)

messages = [
    Message(role=Role.USER, content="서울의 날씨는 어떤가요?")
]

response = client.chat_completion(
    model=Model.HCX_005,
    messages=messages,
    tools=[weather_tool],
    tool_choice="auto",
    max_tokens=1024
)

if response.message.tool_calls:
    # 모델이 함수를 호출하려고 함
    tool_call = response.message.tool_calls[0]
    print(f"함수: {tool_call['function']['name']}")
    print(f"인자: {tool_call['function']['arguments']}")
```

### 구조화된 출력 (HCX-007 전용)

```python
from hyperclovax import HyperClovaX, Model, Message, Role, ResponseFormat, ThinkingEffort
import json

client = HyperClovaX()

# 출력 스키마 정의
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "email": {"type": "string", "format": "email"}
    },
    "required": ["name", "age", "email"]
}

messages = [
    Message(role=Role.USER, content="김철수는 30살입니다. 이메일은 chulsoo@example.com입니다")
]

response = client.chat_completion(
    model=Model.HCX_007,
    messages=messages,
    response_format=ResponseFormat(type="json_schema", schema=schema),
    thinking_effort=ThinkingEffort.NONE,  # 구조화된 출력에는 NONE이어야 함
    max_completion_tokens=200
)

data = json.loads(response.message.content)
print(json.dumps(data, indent=2, ensure_ascii=False))
```

### 텍스트 임베딩

```python
from hyperclovax import HyperClovaX

client = HyperClovaX()

text = "HyperClovaX는 고급 언어 모델입니다."
response = client.embedding(text)

print(f"임베딩 차원: {len(response.embedding)}")  # 1024
print(f"입력 토큰: {response.input_tokens}")
```

### 스트리밍

```python
from hyperclovax import HyperClovaX, Model, Message, Role

client = HyperClovaX()

messages = [
    Message(role=Role.USER, content="1부터 5까지 세어보세요.")
]

stream = client.chat_completion(
    model=Model.HCX_DASH_002,
    messages=messages,
    max_tokens=100,
    stream=True
)

for chunk in stream:
    if "message" in chunk and chunk["message"].get("content"):
        print(chunk["message"]["content"], end="", flush=True)
```

## 중요 사항

### 요청 검증

SDK는 API로 전송하기 전에 일반적인 오류를 포착하기 위해 요청을 자동으로 검증합니다:

- **함수 호출**: 도구 사용 시 `max_tokens` ≥ 1024 검증
- **요청 크기**: 요청 본문이 50MB 제한을 초과하지 않도록 보장
- **시스템 메시지**: 요청당 하나의 시스템 메시지만 있는지 확인
- **기능 호환성**: 모델이 요청된 기능(사고, 비전 등)을 지원하는지 검증
- **매개변수 충돌**: 호환되지 않는 매개변수 조합 감지 (예: 사고와 구조화된 출력)

### 모델별 매개변수

- **HCX-007**: `max_tokens` 대신 `max_completion_tokens` 사용
- **HCX-005, HCX-DASH-002**: `max_tokens` 사용
- **사고 & 구조화된 출력**: 함께 사용할 수 없음 (`thinking_effort="none"` 제외)
- **함수 호출**: `max_tokens` ≥ 1024 필요
- **동적 타임아웃**: SDK가 사고 수준에 따라 타임아웃을 자동 조정 (60-300초)

### 제한 사항

- **구조화된 출력**: HCX-007만 지원
- **비전**: HCX-005만 지원 (요청당 최대 5개, 턴당 1개 이미지)
- **함수 호출**: HCX-DASH-002는 지원하지 않음
- **사고**: HCX-007만 지원
- **요청 크기**: 최대 요청 본문 크기는 50MB
- **시스템 메시지**: 요청당 하나의 시스템 메시지만 허용

## 테스트

pytest로 테스트 실행:

```bash
# API 키 설정
export HYPERCLOVAX_API_KEY="your-api-key"

# 모든 테스트 실행
pytest tests/

# 특정 테스트 파일 실행
pytest tests/test_hcx_007.py

# 상세 출력과 함께 실행
pytest -v tests/
```

## 편의 메서드

SDK는 일반적인 사용 사례를 위한 여러 편의 메서드를 제공합니다:

```python
# 간단한 텍스트 전용 채팅
response = client.simple_chat(
    model=Model.HCX_005,
    user_message="양자 컴퓨팅을 설명해주세요",
    max_tokens=500
)

# 컨텍스트가 있는 질문
response = client.ask_with_context(
    model=Model.HCX_007,
    context="Python은 고수준 프로그래밍 언어입니다...",
    question="주요 특징은 무엇인가요?",
    max_completion_tokens=1000
)

# 대화 계속하기
response = client.continue_conversation(
    model=Model.HCX_DASH_002,
    messages=previous_messages,
    new_message="그것에 대해 더 알려주세요",
    max_tokens=200
)

# 텍스트로 이미지 분석 (HCX-005 전용)
response = client.analyze_image_with_text(
    image_url="https://example.com/chart.png",
    prompt="이 차트에서 어떤 트렌드가 보이나요?",
    max_tokens=500
)
```

## 고급 설정

```python
from hyperclovax import HyperClovaX

# 커스텀 설정
client = HyperClovaX(
    api_key="your-api-key",
    base_url="https://custom-endpoint.com",  # 커스텀 엔드포인트
    request_id="custom-request-id",          # 요청 추적
    enable_rate_limiting=True,                # 클라이언트 측 속도 제한
    timeout=60.0                              # 요청 타임아웃
)

# 컨텍스트 매니저와 함께 사용
with HyperClovaX() as client:
    response = client.chat_completion(...)

# 비동기 사용
import asyncio

async def main():
    client = HyperClovaX()
    response = await client.achat_completion(...)
    await client.aclose()

asyncio.run(main())
```

## 오류 처리

```python
from hyperclovax import (
    HyperClovaX,
    APIError,
    RateLimitError,
    ModelNotSupportedError,
    ValidationError,
    TokenLimitError
)

try:
    response = client.chat_completion(...)
except RateLimitError as e:
    print(f"속도 제한 초과: {e}")
    print(f"재시도 시간: {e.retry_after}초")
except ModelNotSupportedError as e:
    print(f"모델 {e.model}은(는) {e.feature}을(를) 지원하지 않습니다")
except ValidationError as e:
    print(f"잘못된 입력: {e}")
except TokenLimitError as e:
    print(f"토큰 제한 초과: {e}")
except APIError as e:
    print(f"API 오류 {e.status_code}: {e}")
```

## 디버깅

API 요청 및 응답을 디버깅하려면 디버그 모드를 활성화하세요:

```python
# 디버그 로깅 활성화
import logging
logging.basicConfig(level=logging.DEBUG)

# 또는 디버그 유틸리티 사용
from hyperclovax.debug import enable_debug
enable_debug()

# 이렇게 하면 문제 해결을 위해 모든 요청과 응답이 로깅됩니다
```

## 환경 변수

- `HYPERCLOVAX_API_KEY`: 인증을 위한 API 키
- `HYPERCLOVAX_DEBUG`: 디버그 로깅을 활성화하려면 "true"로 설정

## 라이선스

이 프로젝트는 MIT 라이선스 하에 라이선스가 부여됩니다.

## 기여

기여를 환영합니다! Pull Request를 자유롭게 제출해주세요.

## 지원

문제 및 질문은 GitHub 이슈 트래커를 사용해주세요.
