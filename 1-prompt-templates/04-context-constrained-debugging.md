# Prompt 4: Context-Constrained Debugging Prompt

## Original Weak Prompt
```text
My Streamlit app keeps showing an old model 404 error even after I changed .env. Fix it.
```
*Why it is weak:* Doesn't specify how `.env` is loaded, whether the user clicked Rerun vs restarted the process, or what verification check proves the fix works.

## Improved Prompt
```text
Inspect `4-ai-mini-project/app.py` lines 1–35 where `load_dotenv()` and `MODEL_NAME` are initialized.
Context:
- `.env` was edited from `MODEL_NAME=llama-3.3-70b-versatile` to a new model, and the user clicked Streamlit "Rerun" without restarting the server process.
- `app.py` still raised Groq 404 `model_not_found` for `llama-3.3-70b-versatile`.
Task:
1. Identify why `load_dotenv()` ignores `.env` updates across Streamlit reruns.
2. Apply the minimal fix in `app.py` so `.env` changes take effect on rerun regardless of working directory.
3. Verify in Python with `os.environ['MODEL_NAME']` pre-populated to the old value before importing `app`.
```

## Measured Result
- **Root cause identified accurately:** `python-dotenv`'s `load_dotenv()` defaults to `override=False` and searches from the current working directory.
- **Fix applied:** `load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)`.
- **Measured verification:** Running Python with `os.environ['MODEL_NAME'] = 'llama-3.3-70b-versatile'` before importing `app` confirmed `app.MODEL_NAME` updated immediately from `.env` (`True` / `0` 404 errors afterward).
