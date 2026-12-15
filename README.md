# Personal AI Portfolio

- **Name:** Giri Gnana Sunder
- **Course:** T.I.M.E. Placement Training Programme — Generative AI
- **Capstone Mini-Project:** AI-12 — Resume Shortlisting Assistant (`Streamlit · Groq API · Pandas`)

## Skills Learned
- **Prompt Engineering & Evaluation:** Role framing, strict JSON schemas, negative anti-hallucination constraints, rubric design, and before/after regression testing.
- **AI Application Development:** Building end-to-end LLM workflows in Python with Streamlit, Pandas, and the official Groq SDK (`temperature=0.0`).
- **Hybrid Deterministic + AI Design:** Keeping validation, PII Bias Guard, hard filtering, counts, averages, and rankings in Pandas while delegating semantic skill extraction, scoring, and explanation to the LLM.
- **Debugging & Production Resilience:** Diagnosing environment-loading bugs (`load_dotenv(override=True)`), Groq model permissions/quotas (`8,000 TPM` backoff), and browser-verified UI/CSS debugging.
- **Responsible AI Practices:** Anonymized candidate schemas, zero personal-attribute scoring, 2x score stability verification, and Human-in-the-Loop decision support.

---

## Repository Structure

| Folder / File | Contents | Link |
| --- | --- | --- |
| `1-prompt-templates/` | 5 best prompts with original weak prompt, improved prompt, and measured results | [1-prompt-templates/](1-prompt-templates/) |
| `2-ai-coding/` | AI-written code bug discovery, root-cause diagnosis, fix, and verification | [2-ai-coding/](2-ai-coding/) |
| `3-productivity/` | AI-made summary, email, and slide outline with verification notes | [3-productivity/](3-productivity/) |
| `4-ai-mini-project/` | AI-12 Resume Shortlisting Assistant app, prompts, dataset, test log, and sample I/O evidence | [4-ai-mini-project/](4-ai-mini-project/) |
| `5-reflection.md` | Reflection on what AI did well, where it failed, lessons learned, and future changes | [5-reflection.md](5-reflection.md) |

---

## Final Submission Checklist
- [x] Individual AI mini-project is working and ready for demonstration ([`4-ai-mini-project/app.py`](4-ai-mini-project/app.py))
- [x] Project has been tested with multiple inputs (`12/12` Pass in [`4-ai-mini-project/test-log.md`](4-ai-mini-project/test-log.md))
- [x] One improvement and its re-test result are documented ([`4-ai-mini-project/test-log.md`](4-ai-mini-project/test-log.md))
- [x] README includes name, course, and skills
- [x] Five prompt templates include before-and-after versions and results ([`1-prompt-templates/`](1-prompt-templates/))
- [x] One AI coding fix is documented with an explanation ([`2-ai-coding/bug-report-and-fix.md`](2-ai-coding/bug-report-and-fix.md))
- [x] Three productivity samples are included: summary, email, and slide outline ([`3-productivity/`](3-productivity/))
- [x] Individual mini-project files and evidence are included in the repository ([`4-ai-mini-project/`](4-ai-mini-project/))
- [x] Reflection note is complete ([`5-reflection.md`](5-reflection.md))
- [ ] Push repository to GitHub & submit GitHub link (plus Streamlit Community Cloud URL) to the trainer
