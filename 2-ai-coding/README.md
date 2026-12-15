# 2. AI Coding — Bug Discovery, Root Cause & Fix

This folder documents a real bug found in AI-generated application code during development and testing of the Resume Shortlisting Assistant ([`4-ai-mini-project/app.py`](../4-ai-mini-project/app.py)), along with how it was diagnosed, fixed, and verified.

- [bug-report-and-fix.md](bug-report-and-fix.md) — Stale environment configuration across Streamlit reruns (`load_dotenv()` missing `override=True` and explicit path), plus verification evidence.
