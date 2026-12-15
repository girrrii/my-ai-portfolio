# Productivity Sample 2: AI-Made Recruiter Update Email

## AI-Generated Email
**Subject:** Data Analyst Shortlist Ready — AI-12 Screening Summary (`37` Candidates Evaluated)

Hi Hiring Team,

I have completed the initial screening run for the **Data Analyst** role using our anonymized candidate dataset (`45` profiles uploaded; `37` met the `2+` years experience filter) against the required skills (**Python, SQL, Pandas, Power BI**) and nice-to-have skills (**A/B Testing, AWS**).

**Top Shortlisted Profiles (Decision Support):**
- **CAND-022 (90/100):** B.Sc Data Science, 3 yrs experience, matches all 4 must-have skills with a Power BI certification and healthcare claims dashboard project; missing A/B Testing and AWS.
- **CAND-044 & CAND-045 (88/100 each):** B.Tech CS, 3 yrs experience, match all 4 must-have skills plus AWS (retail demand dashboard and prediction API); missing A/B Testing.
- **CAND-037 (85/100):** B.Tech CS, 2 yrs experience, matches all 4 must-have skills (telecom churn dashboard); missing A/B Testing and AWS.
- **CAND-001 (75/100 baseline; 82–85/100 post-rubric):** B.Tech CS, 4 yrs experience, matches all 4 must-have skills with a Microsoft Data Analyst certification; missing A/B Testing and AWS.

The ranked CSV export and side-by-side comparison view are available in the Streamlit dashboard. Please note that AI scoring is decision support only—all final shortlisting and interview decisions remain with the human review panel.

Best regards,  
Giri Gnana Sunder

---

## Verification Note (What I Verified)
- **Candidate IDs, degrees, years, projects & scores:** Cross-checked every listed candidate (`CAND-022`, `CAND-044`, `CAND-045`, `CAND-037`, `CAND-001`) against `4-ai-mini-project/data/candidates.csv` and the recorded `TC-01` output in `4-ai-mini-project/test-log.md`.
- **Counts:** Verified `45` total profiles and `37` filtered profiles (`experience_years >= 2.0`) via Pandas `apply_filters`.
- **No PII / compliance check:** Confirmed no names, genders, ages, or contact details appear in the email, and the mandatory Human-in-the-Loop notice is included.
