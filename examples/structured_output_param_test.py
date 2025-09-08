import os
import json
import argparse
import urllib.request
import urllib.error

from dotenv import load_dotenv

load_dotenv()


API_BASE = "https://clovastudio.stream.ntruss.com"
ENDPOINT = "/v3/chat-completions/HCX-007"


def http_post(url: str, headers: dict, payload: dict, timeout: float = 60.0) -> tuple[int, dict | str]:

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.getcode(), json.loads(body)
            except json.JSONDecodeError:
                return resp.getcode(), body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, body
    except Exception as e:
        return 0, f"REQUEST_ERROR: {e}"


def main():
    parser = argparse.ArgumentParser(description="HyperClovaX Structured Output param naming test (camel vs snake)")
    parser.add_argument("--api-key", dest="api_key", default=os.getenv("HYPERCLOVAX_API_KEY"), help="API key or set HYPERCLOVAX_API_KEY env var")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout seconds (default: 60)")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("API key required. Set HYPERCLOVAX_API_KEY or pass --api-key.")

    url = f"{API_BASE}{ENDPOINT}"
    headers = {
        "Authorization": f"Bearer {args.api_key}",
        "Content-Type": "application/json",
    }

    # Common parts
    messages = [
        {"role": "user", "content": "JSON 스키마로 name과 age만 추출해줘: John is 20."}
    ]
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "number"}
        }
    }

    # 1) camelCase responseFormat
    camel_payload = {
        "messages": messages,
        "responseFormat": {
            "type": "json",
            "schema": schema
        },
        "maxCompletionTokens": 256,
        "temperature": 0.1,
        "thinking": {"effort": "none"}
    }

    # 2) snake_case response_format (교육 목적: SDK 레벨에서 거부되도록 설계됨)
    # snake_payload = {
    #     "messages": messages,
    #     "response_format": {
    #         "type": "json_schema",
    #         "schema": schema
    #     },
    #     "maxCompletionTokens": 256,
    #     "temperature": 0.1,
    #     "thinking": {"effort": "none"}
    # }

    print("=== CAMEL (responseFormat.type=json) ===")
    status, body = http_post(url, headers, camel_payload, timeout=args.timeout)
    print(f"HTTP {status}")
    print(json.dumps(body, ensure_ascii=False, indent=2) if isinstance(body, dict) else body)

    # print("\n=== SNAKE (response_format.type=json_schema) ===")
    # status, body = http_post(url, headers, snake_payload, timeout=args.timeout)
    # print(f"HTTP {status}")
    # print(json.dumps(body, ensure_ascii=False, indent=2) if isinstance(body, dict) else body)


if __name__ == "__main__":
    main()


