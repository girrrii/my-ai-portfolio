# Test Log — Resume Shortlisting Assistant (AI-12)

> Instructions: Execute each test case against the running Streamlit app (`streamlit run app.py`) using `data/candidates.csv` (or the specified test CSV), and record the observed **Actual** behavior and **Pass/Fail** status.

## Test Cases

| Test ID | Test Input / Scenario | Expected Result | Actual | Pass/Fail |
| --- | --- | --- | --- | --- |
| TC-01 | **Normal JD**: Upload `data/candidates.csv`, set min experience `2` years, select all degrees, paste a Data Analyst JD requiring `Python, SQL, Pandas, Power BI` (nice-to-have: `A/B Testing, AWS`). | Pandas filters candidates cleanly; Groq extracts `must_have` and `nice_to_have` skills; candidates are scored `0–100` with 2-line justifications; ranked table is sorted descending by score. | | |
| TC-02 | **JD with no clear skills**: Upload `data/candidates.csv` and paste a vague JD with no concrete skills (e.g., `"Looking for a motivated self-starter who learns quickly and works well in teams."`). | App displays a clear warning that no clear skills were extracted and stops without guessing or scoring candidates. | | |
| TC-03 | **Two identical candidates**: Run a Data Analyst or ML Engineer JD on `data/candidates.csv` including `CAND-044` and `CAND-045` (identical `degree`, `experience_years`, `skills`, `projects`, `certifications`). | `CAND-044` and `CAND-045` receive identical (or near-identical) scores, matched/missing skills, and comparable 2-line justifications; side-by-side comparison shows delta `0.0`. | | |
| TC-04 | **CSV with `"name"` column**: Upload a CSV containing a `name` (or `full_name`) column alongside the required columns. | Bias Guard detects the personal-attribute column, displays a clear error refusing the file, and stops before filtering or any AI call. | | |
| TC-05 | **CSV with `"gender"` column**: Upload a CSV containing a `gender` column. | Bias Guard blocks the upload with a clear error message referencing the `gender` column and stops. | | |
| TC-06 | **CSV with `"age"` column**: Upload a CSV containing an `age` (or `candidate_age`) column. | Bias Guard blocks the upload with a clear error message referencing the `age` column and stops. | | |
| TC-07 | **Empty CSV**: Upload a 0-byte CSV file or a CSV with headers only and 0 rows. | Validation displays a clear `st.error` explaining the CSV is empty or has 0 candidate rows and stops. | | |
| TC-08 | **Missing required column**: Upload a CSV missing `skills` (or `experience_years`). | Validation displays a clear `st.error` listing the missing required column(s) and stops. | | |
| TC-09 | **Filters leaving zero candidates**: Upload `data/candidates.csv` and set minimum experience to `12` with only `BCA` selected in degree multiselect. | Pandas filter shows `0` remaining candidates, displays a clear warning, and disables/stops AI scoring without calling Groq. | | |
| TC-10 | **Invalid API key**: Set `GROQ_API_KEY=gsk_invalid_test_key` in `.env` / secrets and click **Extract JD Skills & Score Candidates**. | App catches the Groq authentication error and displays a clear UI error message without crashing or showing a traceback. | | |
| TC-11 | **Score stability check (2x)**: Select one candidate (e.g., `CAND-001`) and click **Run Stability Check (2x)** (`temperature=0`). | App executes two independent scoring calls and displays Run 1 score, Run 2 score, and their absolute difference (`0` expected at `temperature=0`). | | |
| TC-12 | **Invalid numeric type in CSV**: Upload a CSV where `experience_years` contains non-numeric text (e.g., `"three"`). | Validation displays a clear `st.error` stating `experience_years` must contain valid numeric values and stops. | | |

---

## Prompt Iteration Log (One Prompt Change)

> Instructions: Make **ONE** targeted edit to a prompt in `prompts/`, re-run the same JD and candidate subset, and record the before/after scores and an honest verdict.

- **Prompt File Edited:** _(leave blank to fill after testing)_
- **What Changed:** _(leave blank to fill after testing)_
- **Test JD & Candidate(s) Used:** _(leave blank to fill after testing)_
- **Before Scores:** _(leave blank to fill after testing)_
- **After Scores:** _(leave blank to fill after testing)_
- **Honest Verdict (Did it help?):** _(leave blank to fill after testing)_
