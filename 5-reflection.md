# 5. Reflection — Generative AI Programme & Mini-Project AI-12

**Author:** Giri Gnana Sunder  
**Programme:** T.I.M.E. Placement Training Programme — Generative AI

## What AI Did Well
1. **Rapid full-stack scaffolding:** AI generated a clean, modular Streamlit + Pandas + Groq pipeline (`validate_csv`, `apply_filters`, JSON retry wrappers, side-by-side comparison, and 2x stability UI) far faster than coding from scratch.
2. **Structured prompt enforcement:** With explicit JSON schemas and negative constraints (`DO NOT guess` in `jd_extraction.txt`; strict 2-line and `<45` word rules in `justification.txt`), Groq models consistently returned valid JSON (`0` parse failures across 37 candidates in `TC-01`) and refused to invent skills on vague JDs.
3. **UI design-system translation:** Translating high-level visual requirements (enterprise blue palette, white floating cards, orange CTA, pill badges, light-mode enforcement) into working Streamlit CSS and SVG icons worked well once paired with browser verification.

## Where AI Failed (Observed Issues)
1. **Assumed outdated/unavailable defaults:** Initial code hardcoded `llama-3.3-70b-versatile` as the default model, which threw `404 model_not_found` against my actual Groq project permissions (`models.list()` only exposed `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, and `allam-2-7b`).
2. **Subtle runtime & rate-limit blind spots:** AI-generated `load_dotenv()` lacked `override=True`, causing Streamlit reruns to ignore edited `.env` files, and `call_groq_llm` originally aborted immediately on Groq's 8,000 TPM rate limit during 37-candidate batches.
3. **LLM arithmetic drift & hallucination under weak prompts:** Weak prompts invented non-existent scoring rubrics with wrong addition (`10+18+28+18+20 = 94` labeled `82`) and fabricated soft skills (`"proven leadership"`, `"cultural fit"`). Even with an explicit 60/15/15/10 rubric at `temperature=0`, `CAND-001` showed a 3-point variance (`82` vs `85`) and `CAND-022` scored `100` despite missing nice-to-have skills.
4. **CSS assumptions vs dark base theme:** Custom light CSS initially clashed with Streamlit's dark base theme (making widget labels invisible and clipping the first multiselect pill with an opaque combobox input) until `.streamlit/config.toml` (`base = "light"`) and transparent combobox CSS were added.

## What I Learned
- **Keep deterministic logic in code, not prompts:** Validation, PII Bias Guard, filtering, counts, averages, and rankings belong strictly in Pandas/Python—never inside an LLM prompt.
- **Always verify against live APIs and real browsers:** Checking `client.models.list()`, rate-limit headers (`x-ratelimit-limit-tokens: 8000`, `100 RPD`), and live browser bounding boxes caught bugs that static code review alone missed.
- **Prompt changes have trade-offs:** An edit that improves one dimension (relative ranking and missing-skill recall) can introduce regressions in another (score ceiling inflation or arithmetic jitter), which is why honest before/after measurement matters.

## What I Will Do Differently Next Time
1. **Verify model availability and quotas first** via `models.list()` and header inspection before running large batches, and build rate-limit backoff into batch loops from day one.
2. **Compute composite scores deterministically in Python** (e.g., ask the LLM only to extract structured skill matches/evidence, then compute the final 0–100 weighted score in Python) so scores are 100% reproducible and free of arithmetic drift.
3. **Keep an automated regression script and `.streamlit/config.toml` from the start** so every prompt or UI edit is immediately checked against edge cases and rendered pixels.
