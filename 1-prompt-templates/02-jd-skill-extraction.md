# Prompt 2: JD Skill Extraction (Anti-Hallucination & Strict JSON)

## Original Weak Prompt
```text
List the skills in this job description:
Looking for a motivated self-starter who learns quickly and works well in teams.
```

## Improved Prompt
Used in [`4-ai-mini-project/prompts/jd_extraction.txt`](../4-ai-mini-project/prompts/jd_extraction.txt):

```text
You are an expert technical recruiter assistant.
Extract the required and preferred skills from the following Job Description (JD).

Rules:
1. Return ONLY a valid JSON object with exactly two keys:
   - "must_have": array of concise skill strings explicitly required or core to the role.
   - "nice_to_have": array of concise skill strings listed as preferred, bonus, or secondary.
2. Normalize skill names cleanly (e.g., "Python", "SQL", "FastAPI", "Power BI", "Docker").
3. If the JD is vague, empty, or contains NO clear technical, analytical, or role-specific skills, DO NOT guess or invent skills — return:
   {"must_have": [], "nice_to_have": []}
4. Output strictly JSON with no markdown code fences and no extra commentary.

Job Description:
{job_description}
```

## Measured Result (`openai/gpt-oss-20b`, `temperature=0.0`)
- **Weak prompt output on vague JD:**
  Returned markdown bullets inventing 4 soft-skill categories (`Motivated`, `Self-starter`, `Quick learner`, `Team player`), which is unparseable as JSON and would cause downstream scoring on fabricated criteria.
- **Improved prompt output on vague JD:**
  Returned exact JSON `{"must_have": [], "nice_to_have": []}` — allowing `app.py` to detect empty skill arrays and halt cleanly with a user warning instead of guessing.
- **Improved prompt output on Data Analyst JD (`TC-01`):**
  Returned `{"must_have": ["Python", "SQL", "Pandas", "Power BI"], "nice_to_have": ["A/B Testing", "AWS"]}` (`100%` valid JSON, `0` parse retries needed).
