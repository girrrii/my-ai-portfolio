import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

load_dotenv()


def get_config_value(key: str, default: str = "") -> str:
    """Read config from st.secrets first, falling back to environment variables."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        # st.secrets raises if no secrets.toml exists locally; fall back to .env
        pass
    env_val = os.getenv(key, default)
    return str(env_val).strip() if env_val is not None else default


MODEL_NAME: str = get_config_value("MODEL_NAME", "llama-3.3-70b-versatile")
TEMPERATURE: float = 0.0
PROMPTS_DIR = Path(__file__).parent / "prompts"
SAMPLE_CSV_PATH = Path(__file__).parent / "data" / "candidates.csv"

REQUIRED_COLUMNS = [
    "candidate_id",
    "degree",
    "experience_years",
    "skills",
    "projects",
    "certifications",
]

# Partial-match substrings for bias/PII columns (case-insensitive)
BIAS_SUBSTRINGS = [
    "name",
    "gender",
    "dob",
    "birth",
    "photo",
    "image",
    "avatar",
    "email",
    "mail",
    "phone",
    "mobile",
    "address",
    "religion",
    "marital",
    "nationality",
    "ethnicity",
    "caste",
]
# Token-level patterns so short words like "age" match "age", "user_age", etc.,
# without false positives inside unrelated words like "management" or "average".
BIAS_TOKEN_PATTERN = re.compile(r"(^|[^a-z])(age|sex|pic|ssn)([^a-z]|$)")


def check_bias_columns(columns: list[str]) -> list[str]:
    """Return any column names that appear to contain personal/protected attributes."""
    flagged: list[str] = []
    for col in columns:
        normalized = str(col).strip().lower()
        has_substring = any(term in normalized for term in BIAS_SUBSTRINGS)
        has_token = bool(BIAS_TOKEN_PATTERN.search(normalized))
        if has_substring or has_token:
            flagged.append(str(col))
    return flagged


def validate_csv(file_source: Any) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load and validate uploaded CSV for emptiness, bias columns, schema, and types."""
    if file_source is None:
        return None, "No CSV file provided."

    if hasattr(file_source, "size") and file_source.size == 0:
        return None, "The uploaded CSV file is empty (0 bytes)."

    try:
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        df = pd.read_csv(file_source)
    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV file has no data or headers."
    except pd.errors.ParserError as exc:
        return None, f"Could not parse CSV file: {exc}"
    except UnicodeDecodeError:
        return None, "Could not decode CSV file. Please upload a UTF-8 encoded CSV."
    except Exception as exc:
        return None, f"Failed to read CSV file: {exc}"

    if df.empty:
        return None, "The uploaded CSV file contains headers but 0 candidate rows."

    df.columns = [str(col).strip() for col in df.columns]

    # BIAS GUARD: refuse files containing personal or protected attribute columns
    bias_cols = check_bias_columns(list(df.columns))
    if bias_cols:
        cols_display = ", ".join(f"'{c}'" for c in bias_cols)
        return (
            None,
            f"Bias Guard blocked this file: personal/protected attribute column(s) detected ({cols_display}). "
            "Remove all personal identifiers (e.g., name, gender, age, dob, photo, email, phone, address, "
            "religion, marital status) and upload an anonymized CSV.",
        )

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return (
            None,
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}.",
        )

    if df["candidate_id"].isna().any() or (df["candidate_id"].astype(str).str.strip() == "").any():
        return None, "Column 'candidate_id' contains empty values. Every row must have a unique ID."

    df["candidate_id"] = df["candidate_id"].astype(str).str.strip()
    if df["candidate_id"].duplicated().any():
        dups = df.loc[df["candidate_id"].duplicated(), "candidate_id"].unique().tolist()
        return None, f"Column 'candidate_id' must be unique. Duplicate ID(s) found: {', '.join(dups[:5])}."

    exp_numeric = pd.to_numeric(df["experience_years"], errors="coerce")
    if exp_numeric.isna().any():
        return None, "Column 'experience_years' must contain valid numeric values for all rows."
    if (exp_numeric < 0).any():
        return None, "Column 'experience_years' cannot contain negative values."
    df["experience_years"] = exp_numeric

    for text_col in ["degree", "skills", "projects"]:
        if df[text_col].isna().any() or (df[text_col].astype(str).str.strip() == "").any():
            return None, f"Column '{text_col}' contains empty values. Please populate all rows."
        df[text_col] = df[text_col].astype(str).str.strip()

    df["certifications"] = (
        df["certifications"].fillna("none").astype(str).str.strip().replace("", "none")
    )

    return df[REQUIRED_COLUMNS].copy(), None


def apply_filters(
    df: pd.DataFrame, min_experience: float, selected_degrees: list[str]
) -> pd.DataFrame:
    """Apply deterministic pandas filters before making any LLM calls."""
    if df.empty or not selected_degrees:
        return df.iloc[0:0].copy()
    mask = (df["experience_years"] >= min_experience) & (df["degree"].isin(selected_degrees))
    return df.loc[mask].copy().reset_index(drop=True)


def load_prompt(prompt_name: str) -> str:
    """Load a prompt template file from the prompts/ directory."""
    path = PROMPTS_DIR / f"{prompt_name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(template: str, **kwargs: Any) -> str:
    """Safely substitute {key} placeholders in a single pass without touching literal JSON braces."""
    if not kwargs:
        return template
    pattern = re.compile("|".join(re.escape(f"{{{k}}}") for k in kwargs))
    return pattern.sub(lambda match: str(kwargs[match.group(0)[1:-1]]), template)


def get_groq_client(api_key: str) -> Groq:
    """Create an official Groq SDK client."""
    return Groq(api_key=api_key)


def call_groq_llm(client: Groq, prompt: str) -> Tuple[Optional[str], Optional[str], bool]:
    """Call Groq chat completions with temperature=0 and handle API exceptions cleanly.

    Returns (response_text, error_message, is_fatal_error).
    """
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            return None, "Groq API returned an empty response.", False
        return content.strip(), None, False
    except AuthenticationError:
        return (
            None,
            "Invalid GROQ_API_KEY (authentication failed). Verify your key in `.streamlit/secrets.toml` or `.env`.",
            True,
        )
    except RateLimitError:
        return (
            None,
            "Groq API rate limit reached. Wait a moment and retry, or reduce the candidate batch via filters.",
            True,
        )
    except APIConnectionError:
        return (
            None,
            "Could not connect to the Groq API. Check your internet connection and try again.",
            True,
        )
    except APIStatusError as exc:
        return None, f"Groq API error (status {exc.status_code}): {exc.message}", True
    except Exception as exc:
        return None, f"Unexpected error calling Groq API: {exc}", False


def parse_json_text(raw_text: str) -> Optional[dict[str, Any]]:
    """Parse a JSON object from raw LLM output, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def call_groq_json_with_retry(
    client: Groq,
    prompt: str,
    validator: Callable[[dict[str, Any]], Tuple[bool, Optional[dict[str, Any]]]],
) -> Tuple[Optional[dict[str, Any]], Optional[str], bool]:
    """Call Groq and parse/validate JSON; retry once on invalid or unparseable JSON."""
    for attempt in range(2):
        effective_prompt = prompt
        if attempt == 1:
            effective_prompt = (
                f"{prompt}\n\nIMPORTANT: Your previous response was not valid JSON matching the exact schema. "
                "Respond ONLY with a single valid JSON object and nothing else."
            )

        raw_text, api_err, is_fatal = call_groq_llm(client, effective_prompt)
        if api_err:
            return None, api_err, is_fatal

        assert raw_text is not None
        parsed = parse_json_text(raw_text)
        if parsed is not None:
            is_valid, normalized = validator(parsed)
            if is_valid and normalized is not None:
                return normalized, None, False

    return None, "Invalid or unparseable JSON returned by the model after 1 retry.", False


def _clean_skill_list(raw_val: Any) -> Optional[list[str]]:
    if not isinstance(raw_val, list):
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_val:
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
    return cleaned


def _validate_jd_payload(data: dict[str, Any]) -> Tuple[bool, Optional[dict[str, Any]]]:
    must_have = _clean_skill_list(data.get("must_have"))
    nice_to_have = _clean_skill_list(data.get("nice_to_have"))
    if must_have is None or nice_to_have is None:
        return False, None
    return True, {"must_have": must_have, "nice_to_have": nice_to_have}


def extract_jd_skills(
    client: Groq, job_description: str
) -> Tuple[Optional[dict[str, list[str]]], Optional[str], bool]:
    """Extract must_have and nice_to_have skills from the JD via Groq."""
    template = load_prompt("jd_extraction")
    prompt = render_prompt(template, job_description=job_description.strip())
    return call_groq_json_with_retry(client, prompt, _validate_jd_payload)


def _validate_score_payload(data: dict[str, Any]) -> Tuple[bool, Optional[dict[str, Any]]]:
    raw_score = data.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        # Allow numeric string if cleanly convertible
        try:
            if isinstance(raw_score, str) and raw_score.strip():
                raw_score = float(raw_score.strip())
            else:
                return False, None
        except ValueError:
            return False, None

    score_val = float(raw_score)
    if not (0.0 <= score_val <= 100.0):
        return False, None

    matched = _clean_skill_list(data.get("matched_skills"))
    missing = _clean_skill_list(data.get("missing_skills"))
    if matched is None or missing is None:
        return False, None

    normalized_score = int(score_val) if score_val.is_integer() else round(score_val, 1)
    return True, {
        "score": normalized_score,
        "matched_skills": matched,
        "missing_skills": missing,
    }


def score_candidate(
    client: Groq, candidate_row: dict[str, Any], jd_skills: dict[str, list[str]]
) -> Tuple[Optional[dict[str, Any]], Optional[str], bool]:
    """Score a single candidate using only merit fields (never personal attributes)."""
    template = load_prompt("candidate_scoring")
    must_str = ", ".join(jd_skills["must_have"]) if jd_skills["must_have"] else "none"
    nice_str = ", ".join(jd_skills["nice_to_have"]) if jd_skills["nice_to_have"] else "none"

    prompt = render_prompt(
        template,
        must_have_skills=must_str,
        nice_to_have_skills=nice_str,
        candidate_id=candidate_row["candidate_id"],
        degree=candidate_row["degree"],
        experience_years=candidate_row["experience_years"],
        skills=candidate_row["skills"],
        projects=candidate_row["projects"],
        certifications=candidate_row["certifications"],
    )
    return call_groq_json_with_retry(client, prompt, _validate_score_payload)


def _format_two_lines(text: str) -> str:
    lines = [line.strip(" -*\t") for line in text.splitlines() if line.strip()]
    if len(lines) >= 2:
        return f"{lines[0]}\n{lines[1]}"
    if len(lines) == 1:
        return lines[0]
    return "Matches partial role criteria based on submitted profile.\nReview full skill and project alignment manually."


def generate_justification(
    client: Groq,
    candidate_row: dict[str, Any],
    jd_skills: dict[str, list[str]],
    score_data: dict[str, Any],
) -> Tuple[str, Optional[str], bool]:
    """Generate a concise 2-line justification for a scored candidate."""
    template = load_prompt("justification")
    must_str = ", ".join(jd_skills["must_have"]) if jd_skills["must_have"] else "none"
    nice_str = ", ".join(jd_skills["nice_to_have"]) if jd_skills["nice_to_have"] else "none"
    matched_str = ", ".join(score_data["matched_skills"]) if score_data["matched_skills"] else "none"
    missing_str = ", ".join(score_data["missing_skills"]) if score_data["missing_skills"] else "none"

    prompt = render_prompt(
        template,
        must_have_skills=must_str,
        nice_to_have_skills=nice_str,
        candidate_id=candidate_row["candidate_id"],
        degree=candidate_row["degree"],
        experience_years=candidate_row["experience_years"],
        skills=candidate_row["skills"],
        projects=candidate_row["projects"],
        certifications=candidate_row["certifications"],
        score=score_data["score"],
        matched_skills=matched_str,
        missing_skills=missing_str,
    )
    raw_text, api_err, is_fatal = call_groq_llm(client, prompt)
    if api_err:
        fallback = (
            f"Matched skills: {matched_str} ({candidate_row['experience_years']} yrs exp).\n"
            f"Missing skills: {missing_str}."
        )
        return fallback, api_err, is_fatal
    assert raw_text is not None
    return _format_two_lines(raw_text), None, False


def build_run_signature(filtered_df: pd.DataFrame, job_description: str) -> str:
    """Create a signature so stale results clear automatically when inputs change."""
    payload = f"{MODEL_NAME}|{job_description.strip()}|{filtered_df['candidate_id'].tolist()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def render_sidebar() -> str:
    """Render sidebar configuration, model info, and Responsible AI notice."""
    with st.sidebar:
        st.header("Configuration")
        st.info(f"**Model:** `{MODEL_NAME}`\n\n**Temperature:** `{TEMPERATURE}`")
        api_key = get_config_value("GROQ_API_KEY", "")
        if api_key:
            st.success("GROQ_API_KEY loaded.")
        else:
            st.error(
                "GROQ_API_KEY is missing. Add it to `.streamlit/secrets.toml` or `.env`."
            )
        st.divider()
        st.subheader("Responsible AI Guardrails")
        st.caption(
            "• Bias Guard rejects files with personal attributes.\n"
            "• Scoring uses only degree, experience, skills, projects, and certifications.\n"
            "• All counts, filters, averages, and rankings use pandas.\n"
            "• AI output is decision support only; final hiring decisions stay with a human."
        )
    return api_key


def render_results_section(
    scored_df: pd.DataFrame,
    jd_skills: dict[str, list[str]],
    failed_candidates: list[dict[str, str]],
) -> None:
    """Display extracted skills, ranked shortlist table, and side-by-side comparison."""
    st.subheader("4. Extracted JD Skills & Ranked Shortlist")

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown("**Must-Have Skills**")
        st.write(", ".join(jd_skills["must_have"]) if jd_skills["must_have"] else "_None_")
    with s_col2:
        st.markdown("**Nice-to-Have Skills**")
        st.write(", ".join(jd_skills["nice_to_have"]) if jd_skills["nice_to_have"] else "_None_")

    if failed_candidates:
        failed_ids = ", ".join(item["candidate_id"] for item in failed_candidates)
        st.warning(
            f"{len(failed_candidates)} candidate(s) could not be scored due to invalid AI JSON output "
            f"and were skipped gracefully: {failed_ids}"
        )

    if scored_df.empty:
        st.error("No candidates were successfully scored.")
        return

    # Deterministic pandas sorting and summary statistics
    ranked_df = (
        scored_df.sort_values(by=["score", "candidate_id"], ascending=[False, True])
        .reset_index(drop=True)
        .copy()
    )
    ranked_df.insert(0, "rank", ranked_df.index + 1)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Candidates Scored", int(len(ranked_df)))
    k2.metric("Average Score", f"{ranked_df['score'].mean():.1f}")
    k3.metric("Highest Score", f"{ranked_df['score'].max():.1f}")
    k4.metric("Skipped / Failed", len(failed_candidates))

    total_scored = len(ranked_df)
    if total_scored > 1:
        top_n = st.slider(
            "Show Top N Candidates",
            min_value=1,
            max_value=total_scored,
            value=min(10, total_scored),
            step=1,
        )
    else:
        top_n = 1

    display_df = ranked_df.head(top_n)[
        ["rank", "candidate_id", "score", "matched_skills", "justification"]
    ].copy()
    display_df["matched_skills"] = display_df["matched_skills"].apply(
        lambda items: ", ".join(items) if isinstance(items, list) and items else "none"
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv_bytes = ranked_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Ranked Shortlist (CSV)",
        data=csv_bytes,
        file_name="ranked_shortlist.csv",
        mime="text/csv",
    )

    st.subheader("5. Side-by-Side Candidate Comparison")
    candidate_ids = ranked_df["candidate_id"].tolist()
    if len(candidate_ids) < 2:
        st.info("At least 2 scored candidates are needed for side-by-side comparison.")
        return

    c_sel1, c_sel2 = st.columns(2)
    with c_sel1:
        cand_a_id = st.selectbox("Candidate A", options=candidate_ids, index=0)
    with c_sel2:
        cand_b_id = st.selectbox("Candidate B", options=candidate_ids, index=1)

    row_a = ranked_df.loc[ranked_df["candidate_id"] == cand_a_id].iloc[0]
    row_b = ranked_df.loc[ranked_df["candidate_id"] == cand_b_id].iloc[0]

    cmp1, cmp2 = st.columns(2)
    for col, row, other_row in [(cmp1, row_a, row_b), (cmp2, row_b, row_a)]:
        with col:
            delta = round(float(row["score"]) - float(other_row["score"]), 1)
            st.metric(
                label=f"{row['candidate_id']} (Rank #{int(row['rank'])})",
                value=f"{row['score']} / 100",
                delta=f"{delta:+.1f} vs peer",
            )
            st.markdown(f"**Degree:** {row['degree']}")
            st.markdown(f"**Experience:** {row['experience_years']} years")
            matched_txt = ", ".join(row["matched_skills"]) if row["matched_skills"] else "none"
            missing_txt = ", ".join(row["missing_skills"]) if row["missing_skills"] else "none"
            st.markdown(f"**Matched Skills:** {matched_txt}")
            st.markdown(f"**Missing Skills:** {missing_txt}")
            st.markdown(f"**Projects:** {row['projects']}")
            st.markdown(f"**Certifications:** {row['certifications']}")
            st.markdown("**2-Line Justification:**")
            st.info(row["justification"])


def render_stability_section(
    client_key: str,
    filtered_df: pd.DataFrame,
    jd_skills: Optional[dict[str, list[str]]],
) -> None:
    """Allow re-scoring one chosen candidate twice to verify score stability."""
    st.subheader("6. Score Stability Check (Responsible AI)")
    if not jd_skills:
        st.info("Run the shortlisting pipeline first to test score stability against the JD.")
        return

    candidate_options = filtered_df["candidate_id"].tolist()
    chosen_id = st.selectbox(
        "Select a candidate to score twice independently (temperature=0)",
        options=candidate_options,
        key="stability_candidate_select",
    )

    if st.button("Run Stability Check (2x)"):
        if not client_key:
            st.error("GROQ_API_KEY is missing. Add it to `.streamlit/secrets.toml` or `.env`.")
            return

        candidate_row = (
            filtered_df.loc[filtered_df["candidate_id"] == chosen_id].iloc[0].to_dict()
        )
        client = get_groq_client(client_key)

        with st.spinner(f"Scoring {chosen_id} twice via Groq..."):
            res1, err1, fatal1 = score_candidate(client, candidate_row, jd_skills)
            if err1:
                st.error(f"Run 1 failed: {err1}")
                if fatal1:
                    return
            res2, err2, fatal2 = score_candidate(client, candidate_row, jd_skills)
            if err2:
                st.error(f"Run 2 failed: {err2}")
                if fatal2:
                    return

        if res1 is None or res2 is None:
            st.error("Could not complete both scoring runs for stability check.")
            return

        diff = round(abs(float(res1["score"]) - float(res2["score"])), 1)
        st_c1, st_c2, st_c3 = st.columns(3)
        st_c1.metric("Run 1 Score", f"{res1['score']} / 100")
        st_c2.metric("Run 2 Score", f"{res2['score']} / 100")
        st_c3.metric("Difference", f"{diff}")

        if diff == 0:
            st.success(f"Exact score stability confirmed for `{chosen_id}` (0 point difference).")
        else:
            st.warning(
                f"Observed a {diff}-point difference between runs for `{chosen_id}` despite temperature=0."
            )

        d1, d2 = st.columns(2)
        with d1:
            st.caption("Run 1 Details")
            st.write("**Matched:**", ", ".join(res1["matched_skills"]) or "none")
            st.write("**Missing:**", ", ".join(res1["missing_skills"]) or "none")
        with d2:
            st.caption("Run 2 Details")
            st.write("**Matched:**", ", ".join(res2["matched_skills"]) or "none")
            st.write("**Missing:**", ", ".join(res2["missing_skills"]) or "none")


def main() -> None:
    st.set_page_config(
        page_title="Resume Shortlisting Assistant (AI-12)",
        page_icon="📋",
        layout="wide",
    )
    st.title("Resume Shortlisting Assistant")
    st.caption("Generative AI Mini-Project AI-12 · Powered by Streamlit, Pandas & Groq")

    st.warning(
        "**Disclaimer:** AI output is decision support only; final hiring decisions stay with a human."
    )

    api_key = render_sidebar()

    st.subheader("1. Upload Candidate Dataset (CSV)")
    col_up, col_sample = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload anonymized candidate CSV",
            type=["csv"],
            help="Required columns: candidate_id, degree, experience_years, skills, projects, certifications",
        )
    with col_sample:
        st.write("")
        st.write("")
        use_sample = st.checkbox(
            "Use sample dataset (`data/candidates.csv`)",
            value=False,
            disabled=uploaded_file is not None,
        )

    file_source: Any = None
    if uploaded_file is not None:
        file_source = uploaded_file
    elif use_sample:
        if SAMPLE_CSV_PATH.exists():
            file_source = SAMPLE_CSV_PATH
        else:
            st.error(f"Sample dataset not found at `{SAMPLE_CSV_PATH}`.")
            st.stop()

    if file_source is None:
        st.info("Upload a candidate CSV file or enable the sample dataset to begin.")
        return

    df, err = validate_csv(file_source)
    if err:
        st.error(err)
        st.stop()

    assert df is not None
    st.success(f"Validated **{len(df)}** candidate profiles (Bias Guard passed).")
    with st.expander("Preview Uploaded Candidates", expanded=False):
        st.dataframe(df, use_container_width=True, height=240)

    st.subheader("2. Hard Filters (Pandas — Before AI Calls)")
    max_exp = float(df["experience_years"].max())
    all_degrees = sorted(df["degree"].unique().tolist())

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        min_exp = st.slider(
            "Minimum Experience (years)",
            min_value=0.0,
            max_value=max(max_exp, 1.0),
            value=0.0,
            step=0.5,
        )
    with f_col2:
        selected_degrees = st.multiselect(
            "Allowed Degrees",
            options=all_degrees,
            default=all_degrees,
        )

    filtered_df = apply_filters(df, min_exp, selected_degrees)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Uploaded", len(df))
    m2.metric("Remaining After Filters", len(filtered_df))
    m3.metric("Filtered Out", len(df) - len(filtered_df))

    if filtered_df.empty:
        st.warning(
            "0 candidates remain after applying hard filters. Adjust minimum experience or degree filters."
        )
        st.stop()

    st.subheader("3. Job Description & AI Shortlisting")
    job_description = st.text_area(
        "Paste the Job Description (JD)",
        height=160,
        placeholder=(
            "Example: Looking for a Data Analyst with 2+ years experience in Python, SQL, Pandas, "
            "and Power BI or Tableau. Nice to have: A/B Testing, dbt, or AWS."
        ),
    )

    run_clicked = st.button("Extract JD Skills & Score Candidates", type="primary")
    current_sig = build_run_signature(filtered_df, job_description)

    if run_clicked:
        if not api_key:
            st.error("GROQ_API_KEY is missing. Add it to `.streamlit/secrets.toml` or `.env`.")
            st.stop()

        if not job_description or not job_description.strip():
            st.warning("Please paste a Job Description before running shortlisting.")
            st.stop()

        client = get_groq_client(api_key)

        with st.spinner("Extracting must-have and nice-to-have skills from JD..."):
            jd_skills, jd_err, jd_fatal = extract_jd_skills(client, job_description)

        if jd_err:
            st.error(f"JD extraction failed: {jd_err}")
            st.stop()

        assert jd_skills is not None
        if not jd_skills["must_have"] and not jd_skills["nice_to_have"]:
            st.warning(
                "No clear skills were found in the Job Description. "
                "Please provide a more specific JD with explicit technical or domain skills instead of guessing."
            )
            st.session_state.pop("shortlist_results", None)
            st.stop()

        total_to_score = len(filtered_df)
        progress_bar = st.progress(0.0, text=f"Scoring 0 of {total_to_score} candidates...")
        scored_rows: list[dict[str, Any]] = []
        failed_rows: list[dict[str, str]] = []

        for idx, row in filtered_df.iterrows():
            candidate_dict = row.to_dict()
            cid = candidate_dict["candidate_id"]
            progress_bar.progress(
                idx / total_to_score,
                text=f"Evaluating {cid} ({idx + 1}/{total_to_score})...",
            )

            score_data, score_err, is_fatal = score_candidate(client, candidate_dict, jd_skills)
            if score_err:
                if is_fatal:
                    progress_bar.empty()
                    st.error(score_err)
                    st.stop()
                failed_rows.append({"candidate_id": cid, "error": score_err})
                continue

            assert score_data is not None
            justification, just_err, just_fatal = generate_justification(
                client, candidate_dict, jd_skills, score_data
            )
            if just_fatal and just_err:
                progress_bar.empty()
                st.error(just_err)
                st.stop()

            scored_rows.append(
                {
                    "candidate_id": cid,
                    "degree": candidate_dict["degree"],
                    "experience_years": candidate_dict["experience_years"],
                    "skills": candidate_dict["skills"],
                    "projects": candidate_dict["projects"],
                    "certifications": candidate_dict["certifications"],
                    "score": score_data["score"],
                    "matched_skills": score_data["matched_skills"],
                    "missing_skills": score_data["missing_skills"],
                    "justification": justification,
                }
            )

        progress_bar.progress(1.0, text=f"Completed evaluation of {total_to_score} candidates.")

        st.session_state["shortlist_results"] = {
            "signature": current_sig,
            "scored_df": pd.DataFrame(scored_rows),
            "failed_candidates": failed_rows,
            "jd_skills": jd_skills,
        }

    stored = st.session_state.get("shortlist_results")
    if stored and stored.get("signature") == current_sig:
        render_results_section(
            scored_df=stored["scored_df"],
            jd_skills=stored["jd_skills"],
            failed_candidates=stored["failed_candidates"],
        )
        render_stability_section(
            client_key=api_key,
            filtered_df=filtered_df,
            jd_skills=stored["jd_skills"],
        )
    elif stored and stored.get("signature") != current_sig:
        st.info("Inputs changed (filters, CSV, or JD). Click **Extract JD Skills & Score Candidates** to refresh results.")


if __name__ == "__main__":
    main()
