# Productivity Sample 1: AI-Made Project & Evaluation Summary

## AI-Generated Summary
The **Resume Shortlisting Assistant (AI-12)** is a Streamlit decision-support web application backed by Pandas and the Groq API (`openai/gpt-oss-120b`, `temperature=0.0`). It enables recruiters to upload anonymized candidate CSVs, block files containing personal or protected attributes via an automated Bias Guard, apply deterministic Pandas eligibility filters (minimum experience and degree) before any AI call, extract structured must-have and nice-to-have skills from a Job Description, and generate 0–100 match scores alongside concise 2-line justifications.

Across 12 structured test cases (`TC-01`–`TC-12`) executed against the 45-row synthetic dataset (`data/candidates.csv`), all 12 cases passed. For a Data Analyst JD (`Python, SQL, Pandas, Power BI`; nice-to-have: `A/B Testing, AWS`) with `minimum experience >= 2 years`, Pandas filtered 37 eligible profiles and Groq scored all 37 (`0` failures), with identical test profiles `CAND-044` and `CAND-045` receiving identical scores (`88/100`) and explanations (`0.0` delta). A targeted prompt refinement replacing coarse score bands with an explicit 100-point component rubric improved experience-aligned ranking (`CAND-001` rose from `75` to `82–85`, overtaking 2-year `CAND-037` at `80`) while revealing minor LLM arithmetic drift (`3`-point variance on `CAND-001` and `100` on `CAND-022`).

---

## Verification Note (What I Verified)
- **Dataset row count & schema:** Checked `4-ai-mini-project/data/candidates.csv` directly via `validate_csv` — confirmed **45** rows and 6 anonymized columns (`candidate_id`, `degree`, `experience_years`, `skills`, `projects`, `certifications`).
- **Model & temperature:** Checked `4-ai-mini-project/app.py` and `.env` — confirmed `openai/gpt-oss-120b` and `TEMPERATURE = 0.0`.
- **Filter & test counts:** Checked `TC-01` output — confirmed `37` filtered candidates scored with `0` failures, `CAND-044` & `CAND-045` tied at `88`, and `12/12` pass status in [`4-ai-mini-project/test-log.md`](../4-ai-mini-project/test-log.md).
- **Prompt iteration figures:** Checked pre/post test outputs — confirmed `CAND-001` (`75 → 82/85`), `CAND-037` (`85 → 80`), and `CAND-022` (`90 → 100`) without exaggerating stability.
