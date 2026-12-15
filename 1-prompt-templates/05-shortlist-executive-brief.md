# Prompt 5: Recruiter Shortlist Executive Brief (Pandas-Grounded)

## Original Weak Prompt
```text
Summarize these candidates for a recruiter: CAND-022 (90), CAND-044 (88), CAND-045 (88), CAND-037 (85), CAND-001 (75).
```

## Improved Prompt
```text
You are a hiring analytics assistant. Write a concise recruiter brief using ONLY these verified Pandas statistics and candidate facts. Do not invent attributes or numbers.
Stats: 45 uploaded, 37 matched exp>=2 filter, avg score 47.8, top score 90.
Top 3:
- CAND-022: 90/100 (B.Sc Data Science, 3 yrs, matched Python/SQL/Pandas/Power BI, missing A/B Testing/AWS)
- CAND-044 & CAND-045 (identical profiles): 88/100 (B.Tech CS, 3 yrs, matched Python/SQL/Pandas/Power BI/AWS, missing A/B Testing)
Format: 3 bullet takeaways + 1 Human-in-the-Loop review reminder, under 90 words.
```

## Measured Result (`openai/gpt-oss-20b`, `temperature=0.0`)
- **Weak prompt output:**
  Invented unobserved soft traits (`"excellent communication"`, `"proven leadership"`, `"strong cultural fit with our values"`, `"agile delivery"`), failed to note that `CAND-044` & `CAND-045` are identical profiles, and mischaracterized `CAND-001` (4 years experience) as `"a good fit for entry-level"`.
- **Improved prompt output:**
  - `45 resumes uploaded, 37 passed the ≥2-year experience filter, average match score 47.8, top score 90.`
  - `CAND-022 tops the list (90/100): B.Sc Data Science, 3 yrs, strong in Python/SQL/Pandas/Power BI; lacks A/B Testing & AWS.`
  - `CAND-044 & CAND-045 tie at 88/100: B.Tech CS, 3 yrs, proficient in Python/SQL/Pandas/Power BI/AWS; missing A/B Testing.`
  - `Human-in-the-Loop review recommended to confirm skill gaps and fit before outreach.`
- **Measured improvement:** **71 words** (under 90-word limit), **0 hallucinated soft traits**, exact Pandas figures preserved, and explicit Human-in-the-Loop disclaimer included.
