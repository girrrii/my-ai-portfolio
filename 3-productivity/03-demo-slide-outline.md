# Productivity Sample 3: AI-Made Demo Slide Outline

## AI-Generated Slide Outline (7 Slides)

1. **Slide 1 — Title & Problem Statement**
   - *Resume Shortlisting Assistant (AI-12)* — Giri Gnana Sunder | T.I.M.E. Generative AI Programme
   - Problem: Manual screening of technical resumes is slow and prone to unconscious bias and inconsistent rubrics.
   - Goal: Fair, anonymized, explainable candidate shortlisting with deterministic Pandas gates.

2. **Slide 2 — Anonymized Dataset & Bias Guard**
   - `data/candidates.csv`: 45 synthetic profiles (`candidate_id`, `degree`, `experience_years`, `skills`, `projects`, `certifications`).
   - Bias Guard (`check_bias_columns`) blocks uploads containing `name`, `gender`, `age`, `dob`, `photo`, `email`, `phone`, or protected attributes before any filtering or AI call.

3. **Slide 3 — Hybrid Architecture (Pandas + Groq LLM)**
   - Deterministic Pandas: CSV schema/type validation, hard filters (`min_experience`, `degree`), counts, averages, descending sorting.
   - Groq API (`openai/gpt-oss-120b`, `temperature=0.0`): JD skill JSON extraction → per-candidate scoring → 2-line justification.
   - Strict separation: LLM never sees the full CSV at once and never computes aggregate statistics.

4. **Slide 4 — Live UI Walkthrough (Light-Mode Enterprise Dashboard)**
   - Streamlit light-mode analytics layout: configuration sidebar, Step 1 CSV upload & Bias Guard, Step 2 Pandas filters, Step 3 JD input & orange CTA, Step 4 KPIs & ranked table, Step 5 side-by-side comparison, Step 6 2x score stability check.

5. **Slide 5 — Testing & Edge-Case Verification (`12 / 12 Pass`)**
   - Normal Data Analyst JD (`37/37` scored), vague JD (`{"must_have": [], "nice_to_have": []}` stop), identical pair (`CAND-044` & `CAND-045` tied at `88`), Bias Guard (`name`, `gender`, `age`), empty/bad CSVs, `0`-candidate filter, invalid API key, and 2x stability (`0` baseline diff).

6. **Slide 6 — Prompt Iteration & Honest Trade-Offs**
   - Change in `prompts/candidate_scoring.txt`: 4 coarse score bands → explicit 60/15/15/10 component rubric.
   - Result: Better experience ordering (`CAND-001` `75 → 82/85` above `CAND-037` `80`), accurate `missing_skills` on `CAND-022`, but `3`-point variance (`82` vs `85`) and `100` ceiling inflation on `CAND-022`.

7. **Slide 7 — Responsible AI & Key Learnings**
   - Human-in-the-loop disclaimer, zero PII in prompts, 2x stability check UI, and TPM rate-limit backoff handling.

---

## Verification Note (What I Verified)
- **Architecture & function names:** Verified `check_bias_columns`, `validate_csv`, `apply_filters`, `extract_jd_skills`, `score_candidate`, `generate_justification`, and all 6 UI sections against `4-ai-mini-project/app.py`.
- **Test & prompt-iteration numbers:** Verified all `12/12` test outcomes and before/after scores directly against `4-ai-mini-project/test-log.md`.
- **UI description:** Verified the light-mode layout, orange CTA, and component names against the running Streamlit app at `http://localhost:8501`.
