import json
import os
import time
from io import TextIOWrapper
from pathlib import Path

import gigachat
from tqdm import tqdm

DIR = Path(__file__).parent


def create_model(model: str) -> gigachat.GigaChat:
    base_url = os.getenv("GIGA_CHAT_BASE_URL")
    assert base_url is not None, "GIGA_CHAT_BASE_URL is not set"
    auth_url = os.getenv("GIGA_CHAT_AUTH_URL")
    assert auth_url is not None, "GIGA_CHAT_AUTH_URL is not set"
    credentials = os.getenv("GIGA_CHAT_CREDENTIALS")
    assert credentials is not None, "GIGA_CHAT_CREDENTIALS is not set"

    return gigachat.GigaChat(
        base_url=base_url,
        auth_url=auth_url,
        credentials=credentials,
        profanity_check=False,
        model=model,
        timeout=1000,
    )


def load_jsonl(path: str | Path) -> list[dict]:
    data = []
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def load_data() -> list[dict]:
    return load_jsonl(DIR / "data" / "input_data.jsonl")


def load_processed_prompts(path: str | Path) -> set[str]:
    return {_["prompt"] for _ in load_jsonl(path)} if os.path.exists(path) else set()

def prepare_body(item: dict) -> dict:
    messages = [{"role": "user", "content": item["prompt"]}]
    return {"messages": messages, "temperature": 0.0, "max_tokens": 2048}


def process(
    item: dict, model: gigachat.GigaChat, fp: TextIOWrapper, processed_prompts: set[str]
) -> None:
    if item["prompt"] in processed_prompts:
        return

    body = prepare_body(item)
    for i in range(10):
        try:
            response = model.chat(body)
            output = response.choices[0].message.content
        except Exception as e:
            print(f"Error: {e}")
            time.sleep((i + 1) * 2)
            continue
        assert isinstance(output, str), "Response is not a string"
        fp.write(
            json.dumps(
                {"prompt": item["prompt"], "response": output}, ensure_ascii=False
            )
            + "\n"
        )
        fp.flush()
        return
