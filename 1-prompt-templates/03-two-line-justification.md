# Prompt 3: Two-Line Candidate Justification

## Original Weak Prompt
```text
Explain why CAND-001 got score 82: {candidate_row}
```

## Improved Prompt
Used in [`4-ai-mini-project/prompts/justification.txt`](../4-ai-mini-project/prompts/justification.txt):

```text
You are an objective technical recruiter assistant.
Write a crisp, factual 2-line justification explaining the candidate's match score.

Rules:
1. Reference ONLY the candidate's degree, experience_years, skills, projects, certifications, matched skills, and missing skills.
2. Never mention or infer any personal attributes.
3. Output EXACTLY 2 short lines separated by a single newline:
   - Line 1: Key strengths, matched skills, and relevant project/experience alignment.
   - Line 2: Key missing skills or experience/certification gaps relative to the role.
4. Keep the total response concise (under 45 words) with no bullet points, no numbering, and no markdown formatting.
```

## Measured Result (`openai/gpt-oss-20b`, `temperature=0.0` on `CAND-001`)
- **Weak prompt output:**
  Generated a ~330-word multi-section table inventing a fake rubric (`10+20+30+20+20`), making an arithmetic error (`10+18+28+18+20 = 94`, while claiming `Total = 82`), and fabricating a `"5-year minimum threshold"`.
- **Improved prompt output:**
  ```text
  B.Tech CS, 4 years, strong Python, SQL, Pandas, Power BI; built automated KPI dashboard and churn analysis pipeline.
  Missing A/B Testing and AWS experience, limiting full alignment with role's nice-to-have requirements.
  ```
- **Measured improvement:** Dropped from ~330 words to **34 words**, **exact 2 lines**, **0 fabricated rubrics or thresholds**, and **100% grounded** in the candidate's actual profile.
