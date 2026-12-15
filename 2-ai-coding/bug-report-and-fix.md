# AI Coding Bug Report & Fix: Stale `.env` Configuration on Streamlit Rerun

## 1. AI-Written Code (Before Fix)
When scaffolding [`4-ai-mini-project/app.py`](../4-ai-mini-project/app.py), AI generated the following environment initialization at module import time:

```python
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def get_config_value(key: str, default: str = "") -> str:
    ...
    env_val = os.getenv(key, default)
    return str(env_val).strip() if env_val is not None else default

MODEL_NAME: str = get_config_value("MODEL_NAME", "llama-3.3-70b-versatile")
```

## 2. The Bug Found
After updating `MODEL_NAME` in `.env` from `llama-3.3-70b-versatile` (which returned Groq API `404 model_not_found` for the project's API key) to a supported model (`qwen/qwen3.8-27b`, and later `openai/gpt-oss-120b`) and clicking **Rerun** in Streamlit, the app **still** sent requests to `llama-3.3-70b-versatile` and failed with:

```text
JD extraction failed: Groq API error (status 404): Error code: 404 - {'error': {'message': 'The model llama-3.3-70b-versatile does not exist or you do not have access to it.', 'type': 'invalid_request_error', 'code': 'model_not_found'}}
```

## 3. How I Found It
1. Inspected the actual contents of `.env` using `dotenv_values('.env')`, confirming `MODEL_NAME` was already updated on disk to the new model.
2. Searched `app.py` for all references to `MODEL_NAME`, `load_dotenv`, and `llama-3.3-70b-versatile`.
3. Checked `python-dotenv` behavior: `load_dotenv()` defaults to `override=False` and searches relative to the current working directory.
4. Because Streamlit executes `app.py` inside the same long-lived Python server process on browser **Rerun**, `os.environ["MODEL_NAME"]` remained populated with `"llama-3.3-70b-versatile"` from the initial server launch, so subsequent `load_dotenv()` calls silently ignored the edited `.env` file.

## 4. The Fix
Updated line 13 of [`4-ai-mini-project/app.py`](../4-ai-mini-project/app.py) to pass both an explicit path anchored to `__file__` and `override=True`:

```python
load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)
```

*(I also updated the fallback default on line 30 from `"llama-3.3-70b-versatile"` to `"openai/gpt-oss-120b"` and added short-window TPM backoff in `call_groq_llm`.)*

## 5. Verification
Ran a regression check pre-populating the stale environment variable before importing `app`:

```bash
python -c "import os; os.environ['MODEL_NAME'] = 'llama-3.3-70b-versatile'; import app; print('MODEL_NAME after import:', app.MODEL_NAME)"
```

- **Observed result:** `app.MODEL_NAME` immediately loaded the updated `.env` value (`openai/gpt-oss-120b` after the final config update) and `extract_jd_skills` succeeded without a 404 error.
