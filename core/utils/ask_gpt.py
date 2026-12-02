import os
import json
from threading import Lock
import json_repair
from openai import OpenAI
from core.utils.config_utils import load_key, load_timeout
from rich import print as rprint
from core.utils.decorator import except_handler

# ------------
# cache gpt response
# ------------

LOCK = Lock()
GPT_LOG_FOLDER = 'output/gpt_log'
_CACHE_MISS = object()
# In-memory index keyed by (abs_folder, log_title) -> (disk_signature, {(model, prompt, resp_type): resp}).
# Eliminates O(N^2) full-file JSON rewrite on every call under high LLM concurrency.
_MEM_CACHE = {}

# ------------
# OpenAI client cache (per api_key + base_url).
# Reuses the underlying httpx connection pool across calls, which avoids paying
# TCP + TLS handshake on every request. Handshake cost dominates wall-clock under
# high concurrency on high-RTT links (e.g. local machine -> overseas API),
# where re-building a client for each ask_gpt() invocation made 60 workers
# behave almost serially. The OpenAI sync client is thread-safe.
# ------------
_CLIENT_CACHE = {}
_CLIENT_LOCK = Lock()


def _get_client():
    api_key = load_key("api.key")
    base_url = load_key("api.base_url")
    if 'ark' in base_url:
        base_url = "https://ark.cn-beijing.volces.com/api/v3"  # huoshan base url
    elif 'v1' not in base_url:
        base_url = base_url.strip('/') + '/v1'
    cache_key = (api_key, base_url)
    client = _CLIENT_CACHE.get(cache_key)
    if client is not None:
        return client
    with _CLIENT_LOCK:
        client = _CLIENT_CACHE.get(cache_key)
        if client is None:
            # Some API endpoints behind a CDN/WAF (e.g. Cloudflare) silently block
            # requests whose User-Agent starts with "OpenAI/Python ...". Override
            # it with a generic UA so the request behaves like a normal HTTP client.
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                default_headers={"User-Agent": "python-requests/2.32.3"},
                timeout=load_timeout("llm", 300),
            )
            _CLIENT_CACHE[cache_key] = client
        return client


def _file_sig(path):
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _get_title_index_unlocked(log_title):
    folder = os.path.abspath(GPT_LOG_FOLDER)
    jsonl_path = os.path.join(folder, f"{log_title}.jsonl")
    legacy_path = os.path.join(folder, f"{log_title}.json")
    sig = (_file_sig(jsonl_path), _file_sig(legacy_path))
    key = (folder, log_title)
    cached = _MEM_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1], jsonl_path

    index = {}
    if os.path.exists(legacy_path):
        try:
            with open(legacy_path, 'r', encoding='utf-8') as f:
                for item in json.load(f):
                    if isinstance(item, dict) and "prompt" in item:
                        index[(item.get("model"), item["prompt"], item.get("resp_type"))] = item.get("resp")
        except Exception:
            pass
    if os.path.exists(jsonl_path):
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict) and "prompt" in item:
                        index[(item.get("model"), item["prompt"], item.get("resp_type"))] = item.get("resp")
        except Exception:
            pass

    _MEM_CACHE[key] = (sig, index)
    return index, jsonl_path


def _save_cache(model, prompt, resp_content, resp_type, resp, message=None, log_title="default"):
    record = {
        "model": model,
        "prompt": prompt,
        "resp_content": resp_content,
        "resp_type": resp_type,
        "resp": resp,
        "message": message,
    }
    with LOCK:
        index, jsonl_path = _get_title_index_unlocked(log_title)
        os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        index[(model, prompt, resp_type)] = resp
        folder = os.path.abspath(GPT_LOG_FOLDER)
        legacy_path = os.path.join(folder, f"{log_title}.json")
        _MEM_CACHE[(folder, log_title)] = ((_file_sig(jsonl_path), _file_sig(legacy_path)), index)

def _load_cache(prompt, resp_type, log_title, model=None):
    with LOCK:
        index, _ = _get_title_index_unlocked(log_title)
        val = index.get((model, prompt, resp_type), _CACHE_MISS)
        if val is not _CACHE_MISS:
            return val
        # Backward compat: old callers or legacy entries without model
        if model is None:
            for (_m, p, rt), resp in index.items():
                if p == prompt and rt == resp_type:
                    return resp
        return _CACHE_MISS

# ------------
# ask gpt once
# ------------

@except_handler("GPT request failed", retry=5)
def ask_gpt(prompt, resp_type=None, valid_def=None, log_title="default"):
    if not load_key("api.key"):
        raise ValueError("API key is not set")
    model = load_key("api.model")
    # check cache (scoped by model + prompt + resp_type)
    cached = _load_cache(prompt, resp_type, log_title, model=model)
    if cached is not _CACHE_MISS:
        rprint("use cache response")
        return cached

    client = _get_client()
    response_format = {"type": "json_object"} if resp_type == "json" and load_key("api.llm_support_json") else None

    messages = [{"role": "user", "content": prompt}]

    params = dict(
        model=model,
        messages=messages,
        timeout=load_timeout("llm", 300)
    )
    if response_format is not None:
        params["response_format"] = response_format
    resp_raw = client.chat.completions.create(**params)

    # process and return full result
    if not resp_raw.choices or resp_raw.choices[0].message.content is None:
        raise ValueError("❎ API returned empty choices or null message content")
    resp_content = resp_raw.choices[0].message.content
    if resp_type == "json":
        resp = json_repair.loads(resp_content)
    else:
        resp = resp_content
    
    # check if the response format is valid
    if valid_def:
        valid_resp = valid_def(resp)
        if valid_resp['status'] != 'success':
            _save_cache(model, prompt, resp_content, resp_type, resp, log_title="error", message=valid_resp['message'])
            raise ValueError(f"❎ API response error: {valid_resp['message']}")

    _save_cache(model, prompt, resp_content, resp_type, resp, log_title=log_title)
    return resp


if __name__ == '__main__':
    from rich import print as rprint
    
    result = ask_gpt("""test respond ```json\n{\"code\": 200, \"message\": \"success\"}\n```""", resp_type="json")
    rprint(f"Test json output result: {result}")
