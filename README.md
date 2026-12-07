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

- **Default Model:** `llama-3.3-70b-versatile` (via the official `groq` Python SDK)
- **Temperature:** `0.0` across all LLM calls for deterministic, repeatable scoring
- **Configuration:** Configurable via the `MODEL_NAME` environment variable or Streamlit Secrets, and displayed in the app sidebar.

---

## 4. Test Results (Pass / Fail)

Structured test cases covering normal JDs, vague JDs without clear skills, identical candidates (`CAND-044` / `CAND-045`), Bias Guard rejections (`name`, `gender`, `age`), empty/malformed CSVs, zero-candidate filters, invalid API key handling, and 2x score stability are documented in [`test-log.md`](test-log.md).

- **Offline Validation & App Smoke Checks:** Verified locally against `data/candidates.csv` (see commit verification).
- **End-to-End Live Groq Test Log:** Complete the `Actual` and `Pass/Fail` columns in [`test-log.md`](test-log.md) after running the scenarios with your `GROQ_API_KEY`.

---

## 5. Improvement & Re-Test

[`test-log.md`](test-log.md) includes a dedicated **Prompt Iteration Log** section to document:
1. One targeted prompt change in `prompts/`
2. Before vs. after candidate scores on the same JD
3. An honest verdict on whether the edit improved scoring quality or consistency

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

1. **Clone the repository** and enter the project directory:
   ```bash
   git clone <your-repo-url>
   cd "resume shortlisting placement proj"
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure your Groq API key** (choose one):
   - Copy `.env.example` to `.env` and add your key:
     ```env
     GROQ_API_KEY=gsk_your_actual_key_here
     MODEL_NAME=llama-3.3-70b-versatile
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
3. Select your GitHub repository, branch (`main`), and main file path (`app.py`).
4. Open **Advanced settings → Secrets** and add your key:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_key_here"
   MODEL_NAME = "llama-3.3-70b-versatile"
   ```
5. Click **Deploy** and test end-to-end using `data/candidates.csv`.
