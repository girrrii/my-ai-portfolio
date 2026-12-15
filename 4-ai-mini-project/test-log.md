# Test Log — Resume Shortlisting Assistant (AI-12)

> Executed against `app.py` and `data/candidates.csv` using Groq model `openai/gpt-oss-120b` (`temperature=0.0`).

## Test Cases

| Test ID | Test Input / Scenario | Expected Result | Actual | Pass/Fail |
| --- | --- | --- | --- | --- |
| TC-01 | **Normal JD**: Upload `data/candidates.csv`, set min experience `2` years, select all degrees, paste a Data Analyst JD requiring `Python, SQL, Pandas, Power BI` (nice-to-have: `A/B Testing, AWS`). | Pandas filters candidates cleanly; Groq extracts `must_have` and `nice_to_have` skills; candidates are scored `0–100` with 2-line justifications; ranked table is sorted descending by score. | Pandas filtered `37` of `45` candidates; Groq extracted `must_have: [Python, SQL, Pandas, Power BI]`, `nice_to_have: [A/B Testing, AWS]`; `37/37` scored (`0` failed), sorted descending (`CAND-022`: 90, `CAND-044`: 88, `CAND-045`: 88, `CAND-037`: 85, `CAND-001`: 75) with 2-line justifications. | Pass |
| TC-02 | **JD with no clear skills**: Upload `data/candidates.csv` and paste a vague JD with no concrete skills (e.g., `"Looking for a motivated self-starter who learns quickly and works well in teams."`). | App displays a clear warning that no clear skills were extracted and stops without guessing or scoring candidates. | `extract_jd_skills` returned `{"must_have": [], "nice_to_have": []}` (`err=None`); `app.py` stops with a warning instead of guessing or calling candidate scoring. | Pass |
| TC-03 | **Two identical candidates**: Run a Data Analyst or ML Engineer JD on `data/candidates.csv` including `CAND-044` and `CAND-045` (identical `degree`, `experience_years`, `skills`, `projects`, `certifications`). | `CAND-044` and `CAND-045` receive identical (or near-identical) scores, matched/missing skills, and comparable 2-line justifications; side-by-side comparison shows delta `0.0`. | Both `CAND-044` and `CAND-045` scored `88`, matched `[Python, SQL, Pandas, Power BI, AWS]`, missing `[A/B Testing]`, and produced identical 2-line justifications (score delta `0.0`). | Pass |
| TC-04 | **CSV with `"name"` column**: Upload a CSV containing a `name` (or `full_name`) column alongside the required columns. | Bias Guard detects the personal-attribute column, displays a clear error refusing the file, and stops before filtering or any AI call. | `validate_csv` returned `None` with error: `Bias Guard blocked this file: personal/protected attribute column(s) detected ('name')...` before filtering or LLM calls. | Pass |
| TC-05 | **CSV with `"gender"` column**: Upload a CSV containing a `gender` column. | Bias Guard blocks the upload with a clear error message referencing the `gender` column and stops. | `validate_csv` returned `None` with error: `Bias Guard blocked this file: personal/protected attribute column(s) detected ('gender')...`. | Pass |
| TC-06 | **CSV with `"age"` column**: Upload a CSV containing an `age` (or `candidate_age`) column. | Bias Guard blocks the upload with a clear error message referencing the `age` column and stops. | `validate_csv` returned `None` with error: `Bias Guard blocked this file: personal/protected attribute column(s) detected ('age')...`. | Pass |
| TC-07 | **Empty CSV**: Upload a 0-byte CSV file or a CSV with headers only and 0 rows. | Validation displays a clear `st.error` explaining the CSV is empty or has 0 candidate rows and stops. | 0-byte input returned `"The uploaded CSV file has no data or headers."` (UI `UploadedFile.size == 0` guard returns `"The uploaded CSV file is empty (0 bytes)."`), and headers-only CSV returned `"The uploaded CSV file contains headers but 0 candidate rows."`. | Pass |
| TC-08 | **Missing required column**: Upload a CSV missing `skills` (or `experience_years`). | Validation displays a clear `st.error` listing the missing required column(s) and stops. | Returned `"Missing required column(s): skills. Required columns are: candidate_id, degree, experience_years, skills, projects, certifications."`. | Pass |
| TC-09 | **Filters leaving zero candidates**: Upload `data/candidates.csv` and set minimum experience to `12` with only `BCA` selected in degree multiselect. | Pandas filter shows `0` remaining candidates, displays a clear warning, and disables/stops AI scoring without calling Groq. | `apply_filters(df, 12.0, ["BCA"])` returned `0` rows; `app.py` warns and calls `st.stop()` before rendering JD/AI controls. | Pass |
| TC-10 | **Invalid API key**: Set `GROQ_API_KEY=gsk_invalid_test_key` in `.env` / secrets and click **Extract JD Skills & Score Candidates**. | App catches the Groq authentication error and displays a clear UI error message without crashing or showing a traceback. | Caught `AuthenticationError` cleanly (`fatal=True`) with message: `"Invalid GROQ_API_KEY (authentication failed). Verify your key in .streamlit/secrets.toml or .env."`. | Pass |
| TC-11 | **Score stability check (2x)**: Select one candidate (e.g., `CAND-001`) and click **Run Stability Check (2x)** (`temperature=0`). | App executes two independent scoring calls and displays Run 1 score, Run 2 score, and their absolute difference (`0` expected at `temperature=0`). | Baseline: Run 1 = `82`, Run 2 = `82`, Difference = `0` (`matched: [Python, SQL, Pandas, Power BI]`, `missing: [A/B Testing, AWS]`). Post-rubric-edit re-check: Run 1 = `82`, Run 2 = `85`, Difference = `3`. | Pass |
| TC-12 | **Invalid numeric type in CSV**: Upload a CSV where `experience_years` contains non-numeric text (e.g., `"three"`). | Validation displays a clear `st.error` stating `experience_years` must contain valid numeric values and stops. | Returned `"Column 'experience_years' must contain valid numeric values for all rows."`. | Pass |

---

## Prompt Iteration Log (One Prompt Change)

- **Prompt File Edited:** `prompts/candidate_scoring.txt`
- **What Changed:** Replaced the coarse 4-band qualitative rubric (`0-29`, `30-59`, `60-79`, `80-100`) with an explicit weighted component rubric:
  - Must-have skills (`0-60` proportional)
  - Nice-to-have skills (`0-15` proportional)
  - Experience & Projects (`0-15`)
  - Degree & Certifications (`0-10`)
- **Test JD & Candidate(s) Used:** Data Analyst JD (`must_have`: `Python, SQL, Pandas, Power BI`; `nice_to_have`: `A/B Testing, AWS`) on a 7-candidate subset (`CAND-001`, `CAND-004`, `CAND-012`, `CAND-022`, `CAND-037`, `CAND-044`, `CAND-045`) plus a 2x stability check on `CAND-001`.
- **Before Scores:**
  - `CAND-022`: `90` (missed listing `A/B Testing` and `AWS` in `missing_skills`)
  - `CAND-044` / `CAND-045`: `88` / `88`
  - `CAND-037`: `85`
  - `CAND-001`: `75` (TC-01 batch; `82`/`82` in TC-11)
  - `CAND-004`: `45`
  - `CAND-012`: `20`
- **After Scores:**
  - `CAND-022`: `100` (now lists `missing_skills: [A/B Testing, AWS]`)
  - `CAND-044` / `CAND-045`: `88` / `88`
  - `CAND-001`: `82` (Run 1) / `85` (Run 2)
  - `CAND-037`: `80`
  - `CAND-004`: `51`
  - `CAND-012`: `22`
- **Honest Verdict (Did it help?):** **Partially helped, with a clear trade-off.**
  - *Helped:* Relative ordering improved—`CAND-001` (4 years experience + Microsoft Data Analyst certification) moved from `75` to `82–85`, overtaking 2-year `CAND-037` (`85 -> 80`), `CAND-022` began reporting its missing nice-to-have skills accurately instead of `[]`, and identical profiles `CAND-044`/`CAND-045` remained tied at `88`.
  - *Did not fully solve:* Adding 4 sub-scores inside the LLM introduced slight arithmetic drift—`CAND-022` scored `100` despite missing both nice-to-have skills (`A/B Testing`, `AWS`), and `CAND-001` exhibited a 3-point run-to-run variance (`82` vs `85`) at `temperature=0` (compared to `0` variance in the baseline TC-11 run).
