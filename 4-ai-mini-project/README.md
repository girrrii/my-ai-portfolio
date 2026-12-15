# Resume Shortlisting Assistant (AI-12)

A **Streamlit + Pandas + Groq API** decision-support application that helps recruiters screen anonymized candidate CSVs against a pasted Job Description (JD), producing a ranked, explained shortlist with built-in Responsible AI guardrails.

> **Human-in-the-Loop Disclaimer:** AI output is decision support only; final hiring decisions stay with a human.

---

## 1. Problem & Dataset Source

### Problem
Recruiters often receive dozens of candidate profiles for technical roles and need a transparent, consistent, and bias-free way to filter baseline eligibility, compare candidates against job requirements, and review concise match explanations.

### Dataset Source (Synthetic)
- File: `data/candidates.csv` (**45 synthetic, anonymized candidate profiles**).
- Columns:
  - `candidate_id` (unique identifier, no names)
  - `degree` (e.g., `B.Tech Computer Science`, `M.Sc Statistics`, `M.Tech AI & ML`, `BCA`, `MCA`, `MBA Business Analytics`)
  - `experience_years` (`0` to `12` years)
  - `skills` (semicolon-separated technical and domain skills)
  - `projects` (short project summary)
  - `certifications` (certification title or `none`)
- Includes a mix of strong, partial, and weak matches across Data Analyst, Backend Developer, and ML Engineer roles, plus **two identical profiles** (`CAND-044` and `CAND-045`) for consistency edge-case testing.

---

## 2. AI Workflow & Prompts

All deterministic operations—CSV schema/type validation, Bias Guard checks, minimum experience and degree filtering, counts, averages, and descending rank sorting—are computed strictly with **Pandas** before or after LLM calls. The LLM never receives the full CSV at once and never computes aggregate statistics.

### Step-by-Step Pipeline
1. **CSV Upload & Validation (`validate_csv`)**: Verifies non-empty UTF-8 CSV, required columns, unique `candidate_id`, and valid numeric `experience_years`.
2. **Bias Guard (`check_bias_columns`)**: Refuses any file containing personal or protected attribute columns (case-insensitive partial/token match for `name`, `gender`, `age`, `dob`, `photo`, `image`, `email`, `phone`, `address`, `religion`, `marital`, etc.).
3. **Hard Filters (`apply_filters`)**: Filters by minimum experience and allowed degrees in Pandas before any Groq API call.
4. **JD Skill Extraction (`prompts/jd_extraction.txt`)**: Extracts `must_have` and `nice_to_have` skill lists as strict JSON. Stops with a warning if the JD has no clear skills instead of guessing.
5. **Per-Candidate Scoring (`prompts/candidate_scoring.txt`)**: Evaluates one candidate at a time using only `degree`, `experience_years`, `skills`, `projects`, and `certifications`, returning `score` (0–100), `matched_skills`, and `missing_skills`. Retries invalid JSON once before failing gracefully.
6. **2-Line Justification (`prompts/justification.txt`)**: Produces a concise 2-line factual explanation covering strengths/matches and gaps/missing skills.
7. **Shortlist, Comparison & Stability Check**: Displays a Top-N ranked table, side-by-side comparison of any 2 candidates, and a 2x independent re-score stability check.

---

## 3. Model Name Used

- **Default Model:** `openai/gpt-oss-120b` (via the official `groq` Python SDK; configurable via `MODEL_NAME` in `.env` or Streamlit Secrets, e.g., `openai/gpt-oss-20b` or `qwen/qwen3.8-27b`)
- **Temperature:** `0.0` across all LLM calls for repeatable scoring
- **Configuration:** Displayed in the app sidebar (`Model` and `Temperature`), with built-in backoff for short-window Groq token-per-minute (TPM) limits.

---

## 4. Test Results (Pass / Fail)

- **Offline Validation & Live Groq Test Log:** All **12 test cases (`TC-01`–`TC-12`)** passed (**12 / 12 Pass**) against `data/candidates.csv` and the live Groq API (`openai/gpt-oss-120b`). Full inputs, expected outcomes, and actual outputs are recorded in [`test-log.md`](test-log.md), with full sample I/O and failure observations in [`sample-io-and-failures.md`](sample-io-and-failures.md):

- **TC-01 (Normal JD, `min_experience=2`):** `37/37` filtered candidates scored (`0` failed), sorted descending (`CAND-022`: 90, `CAND-044`/`CAND-045`: 88, `CAND-037`: 85, `CAND-001`: 75) with 2-line justifications — **Pass**
- **TC-02 (Vague JD, no clear skills):** Returned `{"must_have": [], "nice_to_have": []}` and stopped with warning without guessing — **Pass**
- **TC-03 (Identical profiles `CAND-044` & `CAND-045`):** Both scored `88`, identical matched/missing skills and justifications (`0.0` delta) — **Pass**
- **TC-04 / TC-05 / TC-06 (Bias Guard for `name`, `gender`, `age`):** Blocked before filtering or any AI call — **Pass**
- **TC-07 / TC-08 / TC-12 (Empty CSV, missing `skills` column, non-numeric `experience_years`):** Rejected cleanly with clear error messages — **Pass**
- **TC-09 (Zero-candidate filter: `min_exp=12`, `BCA`):** Returned `0` rows and stopped before any Groq call — **Pass**
- **TC-10 (Invalid API key):** Caught `AuthenticationError` cleanly without traceback — **Pass**
- **TC-11 (2x Stability Check on `CAND-001`, `temperature=0`):** Baseline `82` vs `82` (diff `0`); post-edit `82` vs `85` (diff `3`) — **Pass**

---

## 5. Improvement & Re-Test

One targeted edit was made to [`prompts/candidate_scoring.txt`](prompts/candidate_scoring.txt) and re-tested on the same Data Analyst JD across a 7-candidate subset (`CAND-001`, `CAND-004`, `CAND-012`, `CAND-022`, `CAND-037`, `CAND-044`, `CAND-045`):

- **Change:** Replaced the 4 coarse qualitative score bands with an explicit 100-point component rubric (`0–60` must-have skills, `0–15` nice-to-have skills, `0–15` experience & projects, `0–10` degree & certifications).
- **Before → After:** `CAND-022`: `90 → 100`, `CAND-044`/`CAND-045`: `88 → 88`, `CAND-001`: `75 → 82/85`, `CAND-037`: `85 → 80`, `CAND-004`: `45 → 51`, `CAND-012`: `20 → 22`.
- **Honest Verdict:** Partially helped. Relative ranking improved (`CAND-001` with 4 yrs experience moved above 2-yr `CAND-037`, `CAND-022` began listing missing nice-to-have skills instead of `[]`, and `CAND-044`/`CAND-045` stayed tied at `88`), but multi-part addition inside the LLM introduced minor score inflation on `CAND-022` (`100` despite missing nice-to-have skills) and a `3`-point variance on `CAND-001` (`82` vs `85`) at `temperature=0`. See [`test-log.md`](test-log.md) for full details.

---

## 6. Responsible AI Checks

- **Zero Personal Attributes:** Bias Guard blocks files with PII/protected columns before data enters the pipeline; prompts explicitly prohibit inferring personal attributes.
- **Merit-Only Context:** Only `candidate_id`, `degree`, `experience_years`, `skills`, `projects`, and `certifications` are sent to Groq.
- **Deterministic Math via Pandas:** All counts, filter totals, averages, and rankings are computed in Pandas, never by the LLM.
- **Score Stability Check:** Built-in UI button re-scores any selected candidate twice at `temperature=0` and reports the point difference.
- **Human-in-the-Loop Banner:** Prominent UI disclaimer confirms AI output is decision support only.

---

## 7. Live App Link

- **Streamlit Community Cloud URL:** `https://your-app-name.streamlit.app` *(placeholder — replace after deployment)*

---

## Local Setup & Run Instructions

1. **Clone the repository** and enter the mini-project directory:
   ```bash
   git clone <your-repo-url>
   cd my-ai-portfolio/4-ai-mini-project
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure your Groq API key** (choose one):
   - Copy `.env.example` to `.env` and add your key:
     ```env
     GROQ_API_KEY=gsk_your_actual_key_here
     MODEL_NAME=openai/gpt-oss-120b
     ```
   - Or create `.streamlit/secrets.toml` (gitignored):
     ```toml
     GROQ_API_KEY = "gsk_your_actual_key_here"
     ```
4. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

---

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub (verify `.env` and `.streamlit/secrets.toml` are **not** committed; `.gitignore` excludes both).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch (`main`), and main file path (`4-ai-mini-project/app.py`).
4. Ensure `requirements.txt` (or `4-ai-mini-project/requirements.txt`) is selected for dependencies, then open **Advanced settings → Secrets** and add your key:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_key_here"
   MODEL_NAME = "openai/gpt-oss-120b"
   ```
5. Click **Deploy** and test end-to-end using `data/candidates.csv`.
