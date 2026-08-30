import streamlit as st
import sqlite3
import json
import uuid
import pandas as pd
import fitz
from google import genai

# ==========================================
# CONFIGURATION
# ==========================================

DB_NAME = "rfp_evaluation.db"

st.set_page_config(
    page_title="Agentic RFP Evaluation",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# DATABASE
# ==========================================

def create_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS evaluation_criteria (
        criterion_id INTEGER PRIMARY KEY,
        name TEXT,
        description TEXT,
        weight REAL,
        max_score REAL,
        is_active INTEGER
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS supplier_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rfp_run_id TEXT,
        supplier_name TEXT,
        submission_date TEXT,
        experience_rating REAL,
        absolute_score REAL,
        ppi REAL,
        final_rank INTEGER,
        result_json TEXT
    )
    """)

    conn.commit()
    conn.close()


def seed_criteria():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM evaluation_criteria")
    count = cursor.fetchone()[0]

    if count == 0:
        criteria = [
            (1, "Technical Capability",
             "Architecture, integrations and scalability",
             30, 10, 1),

            (2, "Implementation Plan",
             "Timeline, milestones and delivery plan",
             20, 10, 1),

            (3, "Commercial Value",
             "Pricing and commercial value",
             20, 10, 1),

            (4, "Security & Compliance",
             "Security and compliance controls",
             20, 10, 1),

            (5, "Support & Experience",
             "Support model and experience",
             10, 10, 1)
        ]

        cursor.executemany("""
        INSERT INTO evaluation_criteria
        VALUES (?, ?, ?, ?, ?, ?)
        """, criteria)

    conn.commit()
    conn.close()


def load_criteria():
    conn = sqlite3.connect(DB_NAME)

    df = pd.read_sql_query("""
    SELECT *
    FROM evaluation_criteria
    WHERE is_active = 1
    """, conn)

    conn.close()
    return df


# ==========================================
# PDF EXTRACTION
# ==========================================

def extract_pdf_text(uploaded_file):
    pdf_bytes = uploaded_file.getvalue()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    text = ""

    for page in document:
        text += page.get_text()

    document.close()
    return text


# ==========================================
# GEMINI EVALUATION AGENT
# ==========================================

def evaluate_supplier_with_llm(
    client,
    supplier_name,
    document_text,
    criteria_df
):
    criteria_text = ""

    for _, row in criteria_df.iterrows():
        criteria_text += f"""
Criterion ID: {row['criterion_id']}
Name: {row['name']}
Description: {row['description']}
Maximum Score: {row['max_score']}
"""

    prompt = f"""
You are an AI Procurement Evaluation Agent.

Evaluate the supplier proposal using ONLY information
contained in the supplier document.

SUPPLIER:
{supplier_name}

EVALUATION CRITERIA:
{criteria_text}

SUPPLIER DOCUMENT:
{document_text}

RULES:
1. Evaluate every criterion.
2. Do not invent information.
3. Score between 0 and maximum score.
4. Provide justification.
5. Provide evidence.
6. Identify risks.
7. Return ONLY valid JSON.
8. Do not calculate the final ranking, benchmark, or PPI.

RETURN THIS FORMAT:

{{
    "supplier_name": "{supplier_name}",
    "criteria": [
        {{
            "criterion_id": 1,
            "score": 0,
            "max_score": 10,
            "justification": "",
            "evidence": ""
        }}
    ],
    "risks": [],
    "overall_summary": ""
}}
"""

    interaction = client.interactions.create(
        model="gemini-3.6-flash",
        input=prompt
    )

    response_text = interaction.output_text.strip()

    response_text = (
        response_text
        .replace("```json", "")
        .replace("```", "")
        .strip()
    )

    return json.loads(response_text)


# ==========================================
# VALIDATION
# ==========================================

def validate_evaluation(evaluation, criteria_df):
    results = {
        item["criterion_id"]: item
        for item in evaluation.get("criteria", [])
    }

    validated = []

    for _, criterion in criteria_df.iterrows():
        criterion_id = int(criterion["criterion_id"])
        max_score = float(criterion["max_score"])

        result = results.get(criterion_id, {})

        try:
            score = float(result.get("score", 0))
        except (TypeError, ValueError):
            score = 0

        score = max(0, min(score, max_score))

        validated.append({
            "criterion_id": criterion_id,
            "score": score,
            "max_score": max_score,
            "justification": result.get(
                "justification",
                "No justification"
            ),
            "evidence": result.get(
                "evidence",
                "No evidence"
            )
        })

    evaluation["criteria"] = validated
    return evaluation


# ==========================================
# ABSOLUTE SCORE
# ==========================================

def calculate_absolute_score(evaluation, criteria_df):
    total = 0
    scores = {}

    for item in evaluation["criteria"]:
        criterion_id = item["criterion_id"]
        score = item["score"]

        criterion = criteria_df[
            criteria_df["criterion_id"] == criterion_id
        ].iloc[0]

        weighted_score = (
            score / criterion["max_score"]
        ) * criterion["weight"]

        total += weighted_score
        scores[criterion_id] = score

    return total, scores


# ==========================================
# BENCHMARK
# ==========================================

def calculate_benchmarks(all_results, criteria_df):
    benchmarks = {}

    for criterion_id in criteria_df["criterion_id"]:
        scores = [
            supplier["criterion_scores"][criterion_id]
            for supplier in all_results
        ]

        benchmarks[criterion_id] = max(scores)

    return benchmarks


# ==========================================
# PPI
# ==========================================

def calculate_ppi(supplier, benchmarks, criteria_df):
    ppi = 0
    metrics = []

    for _, criterion in criteria_df.iterrows():
        criterion_id = criterion["criterion_id"]
        weight = criterion["weight"]

        supplier_score = supplier[
            "criterion_scores"
        ][criterion_id]

        benchmark = benchmarks[criterion_id]

        if benchmark > 0:
            relative_score = (
                supplier_score / benchmark
            ) * 100
        else:
            relative_score = 0

        gap = supplier_score - benchmark

        ppi += relative_score * weight / 100

        metrics.append({
            "criterion_id": int(criterion_id),
            "supplier_score": supplier_score,
            "benchmark": benchmark,
            "gap": gap,
            "relative_percentage": relative_score,
            "weight": weight
        })

    return ppi, metrics


# ==========================================
# API KEY
# ==========================================

def get_api_key():
    # Best for Streamlit Community Cloud:
    # Settings -> Secrets -> GEMINI_API_KEY = "..."
    try:
        key = st.secrets["GEMINI_API_KEY"]
        if key:
            return key
    except Exception:
        pass

    # Helpful fallback for local testing.
    return st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        help="On Streamlit Cloud, store this in app Secrets instead."
    )


# ==========================================
# INITIALIZE APP
# ==========================================

create_database()
seed_criteria()
criteria_df = load_criteria()

st.title("🤖 Agentic RFP Evaluation System")
st.caption(
    "AI-assisted supplier proposal evaluation with deterministic "
    "scoring, peer benchmarking and ranking."
)

# ==========================================
# CRITERIA UI
# ==========================================

st.header("1. Evaluation Criteria")

st.dataframe(
    criteria_df,
    use_container_width=True,
    hide_index=True
)

total_weight = criteria_df["weight"].sum()

if total_weight == 100:
    st.success("Active criteria weights total 100%.")
else:
    st.warning(
        f"Active criteria weights total {total_weight}%, not 100%."
    )

# ==========================================
# GEMINI CONFIGURATION
# ==========================================

api_key = get_api_key()

# ==========================================
# FILE UPLOAD
# ==========================================

st.header("2. Upload Supplier Proposals")

uploaded_files = st.file_uploader(
    "Upload supplier PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

supplier_data = []

if uploaded_files:
    for file in uploaded_files:
        st.subheader(file.name)

        col1, col2, col3 = st.columns(3)

        with col1:
            supplier_name = st.text_input(
                "Supplier Name",
                key=f"name_{file.name}"
            )

        with col2:
            submission_date = st.date_input(
                "Submission Date",
                key=f"date_{file.name}"
            )

        with col3:
            experience = st.number_input(
                "Experience Rating",
                min_value=0.0,
                max_value=10.0,
                value=5.0,
                step=0.5,
                key=f"experience_{file.name}"
            )

        supplier_data.append({
            "file": file,
            "supplier_name": supplier_name.strip(),
            "submission_date": str(submission_date),
            "experience_rating": experience
        })


# ==========================================
# EVALUATE
# ==========================================

st.header("3. Evaluate Suppliers")

if st.button("🚀 Evaluate Suppliers", type="primary"):
    if not api_key:
        st.error(
            "Gemini API key is missing. Add GEMINI_API_KEY "
            "to Streamlit Secrets or enter it in the sidebar."
        )

    elif not supplier_data:
        st.error("Please upload at least one supplier PDF.")

    elif any(
        not supplier["supplier_name"]
        for supplier in supplier_data
    ):
        st.error("Please enter a name for every supplier.")

    else:
        try:
            client = genai.Client(api_key=api_key)

            all_results = []
            progress = st.progress(0)
            status = st.empty()

            for index, supplier in enumerate(supplier_data):
                status.write(
                    f"Evaluating {supplier['supplier_name']}..."
                )

                document_text = extract_pdf_text(
                    supplier["file"]
                )

                if not document_text.strip():
                    st.warning(
                        f"No extractable text found in "
                        f"{supplier['file'].name}."
                    )

                evaluation = evaluate_supplier_with_llm(
                    client,
                    supplier["supplier_name"],
                    document_text,
                    criteria_df
                )

                evaluation = validate_evaluation(
                    evaluation,
                    criteria_df
                )

                absolute_score, criterion_scores = (
                    calculate_absolute_score(
                        evaluation,
                        criteria_df
                    )
                )

                all_results.append({
                    "supplier_name":
                        supplier["supplier_name"],
                    "submission_date":
                        supplier["submission_date"],
                    "experience_rating":
                        supplier["experience_rating"],
                    "evaluation":
                        evaluation,
                    "absolute_score":
                        absolute_score,
                    "criterion_scores":
                        criterion_scores
                })

                progress.progress(
                    (index + 1) / len(supplier_data)
                )

            # Benchmarks
            benchmarks = calculate_benchmarks(
                all_results,
                criteria_df
            )

            # PPI
            for supplier in all_results:
                ppi, metrics = calculate_ppi(
                    supplier,
                    benchmarks,
                    criteria_df
                )

                supplier["ppi"] = ppi
                supplier["metrics"] = metrics

            # Deterministic ranking:
            # 1) Higher PPI
            # 2) Earlier submission date
            # 3) Higher experience rating
            # 4) Supplier name ascending
            all_results = sorted(
                all_results,
                key=lambda x: (
                    -x["ppi"],
                    x["submission_date"],
                    -x["experience_rating"],
                    x["supplier_name"].lower()
                )
            )

            for rank, supplier in enumerate(
                all_results,
                start=1
            ):
                supplier["final_rank"] = rank

            # Save to SQLite
            rfp_run_id = str(uuid.uuid4())

            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()

            for supplier in all_results:
                cursor.execute("""
                INSERT INTO supplier_results
                (
                    rfp_run_id,
                    supplier_name,
                    submission_date,
                    experience_rating,
                    absolute_score,
                    ppi,
                    final_rank,
                    result_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    rfp_run_id,
                    supplier["supplier_name"],
                    supplier["submission_date"],
                    supplier["experience_rating"],
                    supplier["absolute_score"],
                    supplier["ppi"],
                    supplier["final_rank"],
                    json.dumps(
                        supplier,
                        default=str
                    )
                ))

            conn.commit()
            conn.close()

            st.session_state["all_results"] = all_results
            st.session_state["rfp_run_id"] = rfp_run_id

            status.empty()
            st.success("Evaluation completed successfully!")

        except json.JSONDecodeError:
            st.error(
                "Gemini returned an invalid JSON response. "
                "Please try the evaluation again."
            )

        except Exception as e:
            st.error(f"Evaluation failed: {e}")


# ==========================================
# RESULTS UI
# ==========================================

if "all_results" in st.session_state:
    all_results = st.session_state["all_results"]
    rfp_run_id = st.session_state["rfp_run_id"]

    st.header("4. Supplier Leaderboard")

    leaderboard = pd.DataFrame([
        {
            "Rank": supplier["final_rank"],
            "Supplier": supplier["supplier_name"],
            "Absolute Score": round(
                supplier["absolute_score"], 2
            ),
            "PPI": round(supplier["ppi"], 2),
            "Submission Date":
                supplier["submission_date"],
            "Experience Rating":
                supplier["experience_rating"]
        }
        for supplier in all_results
    ])

    st.dataframe(
        leaderboard,
        use_container_width=True,
        hide_index=True
    )

    # Winner UI
    winner = all_results[0]

    st.header("🏆 RFP Winner")
    st.success(
        f"Winner: {winner['supplier_name']}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rank",
        winner["final_rank"]
    )
    col2.metric(
        "Absolute Score",
        f"{winner['absolute_score']:.2f}"
    )
    col3.metric(
        "PPI",
        f"{winner['ppi']:.2f}"
    )

    # Detailed scorecards
    st.header("5. Detailed Scorecards")

    for supplier in all_results:
        with st.expander(
            f"Rank {supplier['final_rank']} - "
            f"{supplier['supplier_name']}"
        ):
            st.write(
                supplier["evaluation"].get(
                    "overall_summary",
                    ""
                )
            )

            score_rows = []

            for metric in supplier["metrics"]:
                criterion_id = metric["criterion_id"]

                criterion_row = criteria_df[
                    criteria_df["criterion_id"]
                    == criterion_id
                ].iloc[0]

                evaluation_item = next(
                    item
                    for item in supplier[
                        "evaluation"
                    ]["criteria"]
                    if item["criterion_id"]
                    == criterion_id
                )

                score_rows.append({
                    "Criterion":
                        criterion_row["name"],
                    "Score":
                        metric["supplier_score"],
                    "Benchmark":
                        metric["benchmark"],
                    "Gap":
                        round(metric["gap"], 2),
                    "Relative %":
                        round(
                            metric[
                                "relative_percentage"
                            ],
                            2
                        ),
                    "Weight":
                        metric["weight"],
                    "Evidence":
                        evaluation_item[
                            "evidence"
                        ],
                    "Justification":
                        evaluation_item[
                            "justification"
                        ]
                })

            st.dataframe(
                pd.DataFrame(score_rows),
                use_container_width=True,
                hide_index=True
            )

            risks = supplier[
                "evaluation"
            ].get("risks", [])

            if risks:
                st.subheader("Risks")
                for risk in risks:
                    st.warning(risk)

    # Run details + download
    st.header("6. Run Details")
    st.code(rfp_run_id)

    output_json = json.dumps(
        {
            "rfp_run_id": rfp_run_id,
            "results": all_results
        },
        indent=4,
        default=str
    )

    st.download_button(
        "⬇️ Download Results JSON",
        data=output_json,
        file_name="rfp_results.json",
        mime="application/json"
    )

# ==========================================
# PREVIOUS WINNER FROM SQLITE
# ==========================================

st.divider()
st.header("Previous Saved Winner")

if st.button("Show Latest Saved Winner"):
    conn = sqlite3.connect(DB_NAME)

    winner_df = pd.read_sql_query("""
    SELECT
        supplier_name,
        absolute_score,
        ppi,
        final_rank
    FROM supplier_results
    WHERE rfp_run_id = (
        SELECT rfp_run_id
        FROM supplier_results
        ORDER BY id DESC
        LIMIT 1
    )
    AND final_rank = 1
    LIMIT 1
    """, conn)

    conn.close()

    if winner_df.empty:
        st.info("No saved evaluation results found yet.")
    else:
        saved_winner = winner_df.iloc[0]

        st.success(
            f"🏆 Winner: "
            f"{saved_winner['supplier_name']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Rank",
            int(saved_winner["final_rank"])
        )

        c2.metric(
            "Absolute Score",
            f"{saved_winner['absolute_score']:.2f}"
        )

        c3.metric(
            "PPI",
            f"{saved_winner['ppi']:.2f}"
        )

st.caption(
    "Note: SQLite storage on Streamlit Community Cloud is "
    "suitable for a demo but should not be treated as permanent "
    "production storage."
)
