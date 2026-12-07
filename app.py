import json
import os
import re
from pathlib import Path
from typing import Any, Optional, Tuple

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

    # Check byte size when dealing with Streamlit UploadedFile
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

    # Normalize header whitespace while preserving original names for clear error reporting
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

    # Validate candidate_id: non-empty and unique
    if df["candidate_id"].isna().any() or (df["candidate_id"].astype(str).str.strip() == "").any():
        return None, "Column 'candidate_id' contains empty values. Every row must have a unique ID."

    df["candidate_id"] = df["candidate_id"].astype(str).str.strip()
    if df["candidate_id"].duplicated().any():
        dups = df.loc[df["candidate_id"].duplicated(), "candidate_id"].unique().tolist()
        return None, f"Column 'candidate_id' must be unique. Duplicate ID(s) found: {', '.join(dups[:5])}."

    # Validate experience_years: numeric and >= 0
    exp_numeric = pd.to_numeric(df["experience_years"], errors="coerce")
    if exp_numeric.isna().any():
        return None, "Column 'experience_years' must contain valid numeric values for all rows."
    if (exp_numeric < 0).any():
        return None, "Column 'experience_years' cannot contain negative values."
    df["experience_years"] = exp_numeric

    # Validate remaining text fields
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
            "• AI output is decision support only; final hiring decisions stay with a human."
        )
    return api_key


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
    with st.expander("Preview Uploaded Candidates", expanded=True):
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

    if not api_key:
        st.info("Configure `GROQ_API_KEY` to enable JD skill extraction and AI scoring.")


if __name__ == "__main__":
    main()
