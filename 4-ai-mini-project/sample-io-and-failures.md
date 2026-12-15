# Sample Inputs, Outputs, Failure Observations & Improvement Evidence (AI-12)

## 1. Sample Inputs & Outputs

### Sample A — Normal Data Analyst JD (`TC-01`)
- **Dataset:** `data/candidates.csv` (`45` synthetic profiles)
- **Pandas Hard Filters:** `min_experience = 2.0`, `allowed_degrees = all 9 degrees` → **`37` candidates remaining**, `8` filtered out
- **Job Description Input:**
  > We are hiring a Data Analyst with at least 2 years of experience. Must-have skills: Python, SQL, Pandas, Power BI. Nice-to-have skills: A/B Testing, AWS.
- **Extracted JD JSON (`openai/gpt-oss-120b`):**
  ```json
  {
    "must_have": ["Python", "SQL", "Pandas", "Power BI"],
    "nice_to_have": ["A/B Testing", "AWS"]
  }
  ```
- **Observed Ranked Output (Top 5 of 37):**
  | Rank | Candidate ID | Score | Matched Skills | Missing Skills | 2-Line Justification |
  | --- | --- | --- | --- | --- | --- |
  | 1 | `CAND-022` | `90` | Python, SQL, Pandas, Power BI | `[]` | B.Sc Data Science graduate with 3 years experience, strong Python, SQL, Pandas, Power BI skills, and a Power BI certification; built weekly healthcare claims dashboards aligning with role. / No required skills missing; lacks A/B Testing and AWS experience. |
  | 2 | `CAND-044` | `88` | Python, SQL, Pandas, Power BI, AWS | A/B Testing | B.Tech CS graduate with 3 years experience, proficient in Python, SQL, Pandas, Power BI and AWS, demonstrated via retail demand dashboard and prediction API. / Lacks A/B Testing experience. |
  | 3 | `CAND-045` | `88` | Python, SQL, Pandas, Power BI, AWS | A/B Testing | B.Tech CS graduate with 3 years experience, proficient in Python, SQL, Pandas, Power BI and AWS, demonstrated via retail demand dashboard and prediction API. / Lacks A/B Testing experience. |
  | 4 | `CAND-037` | `85` | Python, SQL, Pandas, Power BI | A/B Testing, AWS | B.Tech CS graduate with 2 years experience, proficient in Python, SQL, Pandas, Power BI, demonstrated via telecom churn dashboard project. / Lacks A/B Testing and AWS experience/certifications. |
  | 5 | `CAND-001` | `75` | Python, SQL, Pandas, Power BI | A/B Testing, AWS | B.Tech CS graduate with 4 years experience, strong in Python, SQL, Pandas, Power BI, proven by automated sales KPI dashboard and churn cohort analysis project. / Missing A/B Testing experience and AWS knowledge/certification. |

### Sample B — Edge Case: Vague JD (`TC-02`)
- **Input:** `"Looking for a motivated self-starter who learns quickly and works well in teams."`
- **Output:** `{"must_have": [], "nice_to_have": []}` → UI displays warning and stops before scoring any candidates.

### Sample C — Edge Case: Bias Guard Rejection (`TC-04`–`TC-06`)
- **Input:** Candidate CSV containing `name`, `gender`, or `age` column.
- **Output:** `Bias Guard blocked this file: personal/protected attribute column(s) detected ('name')...` → Stops before Pandas filters or Groq calls.

---

## 2. Failure Observations During Development & Testing
1. **Groq `404 model_not_found`:** The initial default `llama-3.3-70b-versatile` was not accessible on the active Groq API key (`client.models.list()` showed `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, and `allam-2-7b`).
2. **Stale `.env` on Streamlit Rerun:** `load_dotenv()` defaulted to `override=False`, so updating `MODEL_NAME` in `.env` did not take effect until `override=True` and explicit `Path(__file__).parent / ".env"` were added.
3. **Groq Free-Tier Quota & TPM Limits:** `qwen/qwen3.8-27b` hit its `100` RPD daily cap during testing, and `openai/gpt-oss-120b` enforced `8,000` tokens per minute (`x-ratelimit-limit-tokens: 8000`). Adding `_retry_wait_seconds` backoff in `call_groq_llm` allowed all `37` candidates (`75` sequential calls) in `TC-01` to complete with `0` failures.
4. **LLM Scoring Inconsistency Under Qualitative Bands:** In `TC-01`, `CAND-001` (4 yrs exp + Microsoft Data Analyst cert) scored `75` behind `CAND-037` (2 yrs exp, `85`), and scored `82` in standalone `TC-11`.

---

## 3. Improvement Evidence (`prompts/candidate_scoring.txt`)
- **Edit:** Replaced the 4 qualitative score bands (`0-29`, `30-59`, `60-79`, `80-100`) with an explicit weighted rubric (`0-60` must-have, `0-15` nice-to-have, `0-15` experience/projects, `0-10` degree/certifications).
- **Evidence (same Data Analyst JD, 7-candidate subset):**
  - `CAND-001`: `75 → 82 / 85` (moved above `CAND-037`, which shifted `85 → 80`)
  - `CAND-022`: `90 → 100` (now accurately lists `missing_skills: [A/B Testing, AWS]` instead of `[]`)
  - `CAND-044` / `CAND-045`: `88 → 88` (identical profiles remained tied)
  - `CAND-004`: `45 → 51`; `CAND-012`: `20 → 22`
- **Honest Trade-Off:** Relative ordering and `missing_skills` accuracy improved, while LLM arithmetic across 4 components introduced a `3`-point variance on `CAND-001` (`82` vs `85`) and pushed `CAND-022` to `100` despite missing nice-to-have skills.
