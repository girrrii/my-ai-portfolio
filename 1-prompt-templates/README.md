# 1. Prompt Templates (Before, Improved & Measured Results)

This folder documents **five prompt templates** developed and tested during the T.I.M.E. Generative AI programme and Mini-Project AI-12. Each template shows:
1. The **original weak prompt**
2. The **improved prompt**
3. **Measured before-and-after results** observed directly on Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b` at `temperature=0.0`)

| # | Template | Core Technique | File |
| --- | --- | --- | --- |
| 1 | Candidate Rubric Scoring | Explicit 100-pt component rubric + strict JSON schema | [01-candidate-scoring-rubric.md](01-candidate-scoring-rubric.md) |
| 2 | JD Skill Extraction | Negative constraint (`DO NOT guess`) + strict JSON | [02-jd-skill-extraction.md](02-jd-skill-extraction.md) |
| 3 | Two-Line Candidate Justification | Strict line-count, word budget & merit-only grounding | [03-two-line-justification.md](03-two-line-justification.md) |
| 4 | Context-Constrained Bug Debugging | Exact file/line, symptom, and verification constraints | [04-context-constrained-debugging.md](04-context-constrained-debugging.md) |
| 5 | Recruiter Shortlist Executive Brief | Grounding LLM strictly on pre-computed Pandas metrics | [05-shortlist-executive-brief.md](05-shortlist-executive-brief.md) |
