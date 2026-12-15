# Prompt 1: Candidate Rubric Scoring (Merit-Only JSON Evaluation)

## Original Weak Prompt
Used a coarse 4-band qualitative rubric (`0-29`, `30-59`, `60-79`, `80-100`) where `"80-100"` required `"all or nearly all must-have skills plus nice-to-have skills"`, leaving borderline candidates without nice-to-have skills ambiguous:

```text
Scoring Rubric (0 to 100):
- 0-29: Weak match (missing most must-have skills and lacking relevant projects/experience)
- 30-59: Partial match (covers some must-have skills or related experience, but notable gaps remain)
- 60-79: Solid match (covers most must-have skills with relevant projects/experience)
- 80-100: Strong match (covers all or nearly all must-have skills plus nice-to-have skills, relevant projects, and certifications)
```

## Improved Prompt
Replaced the coarse bands in [`4-ai-mini-project/prompts/candidate_scoring.txt`](../4-ai-mini-project/prompts/candidate_scoring.txt) with an explicit 100-point component breakdown while keeping strict merit-only rules and JSON schema:

```text
Scoring Rubric (0 to 100 — sum these components):
- Must-have skills (0-60): Award up to 60 points proportionally to how many must-have skills the candidate demonstrates across skills or projects (all must-have skills = 60).
- Nice-to-have skills (0-15): Award up to 15 points proportionally for nice-to-have skills present in skills, projects, or certifications.
- Experience & Projects (0-15): Award up to 15 points for relevant years of experience and domain-aligned project depth.
- Degree & Certifications (0-10): Award up to 10 points for relevant degree alignment and role-relevant certifications.
```

## Measured Result (`openai/gpt-oss-120b`, `temperature=0.0`)
Tested on the same Data Analyst JD (`must_have`: Python, SQL, Pandas, Power BI; `nice_to_have`: A/B Testing, AWS) across 7 candidates:

| Candidate | Experience & Cert | Before Score (Missing Skills) | After Score (Missing Skills) |
| --- | --- | --- | --- |
| `CAND-022` | 3 yrs, Power BI cert | `90` (`[]` — omitted gaps) | `100` (`[A/B Testing, AWS]`) |
| `CAND-044` | 3 yrs, AWS cert | `88` (`[A/B Testing]`) | `88` (`[A/B Testing]`) |
| `CAND-045` | 3 yrs, AWS cert (identical) | `88` (`[A/B Testing]`) | `88` (`[A/B Testing]`) |
| `CAND-001` | 4 yrs, Data Analyst cert | `75` (`[A/B Testing, AWS]`) | `82` / `85` (`[A/B Testing, AWS]`) |
| `CAND-037` | 2 yrs, Google Data cert | `85` (`[A/B Testing, AWS]`) | `80` (`[A/B Testing, AWS]`) |
| `CAND-004` | 6 yrs, 2/4 must-have | `45` (`[Python, Pandas, A/B Testing, AWS]`) | `51` (`[Python, Pandas]`) |
| `CAND-012` | 3 yrs, 1/4 must-have | `20` (`[SQL, Pandas, Power BI]`) | `22` (`[SQL, Pandas, Power BI]`) |

**Takeaway:** Relative ranking improved (`CAND-001` with 4 years experience moved above 2-year `CAND-037`, `CAND-022` stopped returning `missing_skills: []`, and identical profiles `CAND-044`/`CAND-045` remained tied at `88`), though multi-part addition inside the LLM introduced a `3`-point variance on `CAND-001` (`82` vs `85`) and inflated `CAND-022` to `100`.
