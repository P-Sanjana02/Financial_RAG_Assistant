
import streamlit as st
import pandas as pd
import plotly.express as px
import re

from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOG_DIR = PROJECT_ROOT / "logs"

AUDIT_LOG = LOG_DIR / "audit_log.csv"
GENAI_LOG = LOG_DIR / "genai_log.csv"


# --------------------------------------------------
# LOAD AUDIT LOG DATA
# --------------------------------------------------

def load_analytics_data():

    if not AUDIT_LOG.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(AUDIT_LOG)

        if df.empty:
            return df

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

        df = df.dropna(subset=["timestamp"])

        return df

    except Exception as error:

        st.error(
            f"Unable to read audit log: {error}"
        )

        return pd.DataFrame()


# --------------------------------------------------
# LOAD DOCUMENT ANALYTICS
# --------------------------------------------------

def load_document_analytics():

    if not GENAI_LOG.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(GENAI_LOG)

        if df.empty or "sources" not in df.columns:
            return pd.DataFrame()

        document_names = []

        for sources in df["sources"].dropna():

            citations = re.findall(
                r"\[([^,\]]+),\s*Page\s+\d+\]",
                str(sources)
            )

            # Count each document once per query
            unique_documents = set(citations)

            document_names.extend(unique_documents)

        if not document_names:
            return pd.DataFrame()

        document_counts = (
            pd.Series(document_names)
            .value_counts()
            .reset_index()
        )

        document_counts.columns = [
            "Document",
            "Query Count"
        ]

        return document_counts

    except Exception as error:

        st.error(
            f"Unable to read document analytics: {error}"
        )

        return pd.DataFrame()


# --------------------------------------------------
# ANALYTICS DASHBOARD
# --------------------------------------------------

def render_analytics_dashboard():

    st.header("📊 Analytics Dashboard")

    df = load_analytics_data()

    if df.empty:

        st.info(
            "No analytics data available yet. "
            "Ask some questions in the Chat Assistant first."
        )

        return

    # --------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------

    total_queries = len(df)

    answered_queries = (
        df["status"] == "ANSWERED"
    ).sum()

    unanswered_queries = (
        df["status"] == "UNANSWERED"
    ).sum()

    answer_rate = (
        answered_queries / total_queries * 100
        if total_queries > 0
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Queries",
        total_queries
    )

    col2.metric(
        "Answered Queries",
        int(answered_queries)
    )

    col3.metric(
        "Unanswered Queries",
        int(unanswered_queries)
    )

    col4.metric(
        "Answer Rate",
        f"{answer_rate:.2f}%"
    )

    st.divider()

    # --------------------------------------------------
    # ANSWER STATUS DISTRIBUTION
    # --------------------------------------------------

    st.subheader("Answer Status Distribution")

    status_data = (
        df["status"]
        .value_counts()
        .reset_index()
    )

    status_data.columns = [
        "Status",
        "Count"
    ]

    fig_status = px.pie(
        status_data,
        names="Status",
        values="Count",
        hole=0.4,
        title="Answered vs Unanswered Questions"
    )

    st.plotly_chart(
        fig_status,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------
    # QUERY VOLUME TREND
    # --------------------------------------------------

    st.subheader("Query Volume Over Time")

    df["date"] = df["timestamp"].dt.date

    daily_queries = (
        df.groupby("date")
        .size()
        .reset_index(name="Queries")
    )

    fig_trend = px.line(
        daily_queries,
        x="date",
        y="Queries",
        markers=True,
        title="Daily Query Trend"
    )

    st.plotly_chart(
        fig_trend,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------
    # FREQUENTLY UNANSWERED QUESTIONS
    # --------------------------------------------------

    st.subheader("Frequently Unanswered Questions")

    unanswered = df[
        df["status"] == "UNANSWERED"
    ]

    if unanswered.empty:

        st.success(
            "No unanswered questions recorded."
        )

    else:

        unanswered_counts = (
            unanswered["question"]
            .value_counts()
            .reset_index()
        )

        unanswered_counts.columns = [
            "Question",
            "Count"
        ]

        st.dataframe(
            unanswered_counts,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # --------------------------------------------------
    # FREQUENTLY ASKED QUESTIONS
    # --------------------------------------------------

    st.subheader("Frequently Asked Questions")

    frequent_questions = (
        df["question"]
        .value_counts()
        .reset_index()
    )

    frequent_questions.columns = [
        "Question",
        "Count"
    ]

    st.dataframe(
        frequent_questions.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # TOP QUERIED DOCUMENTS
    # --------------------------------------------------

    st.subheader("Top Queried Documents")

    document_data = load_document_analytics()

    if document_data.empty:

        st.info(
            "No document citation data available yet. "
            "Ask questions that retrieve document sources first."
        )

    else:

        fig_documents = px.bar(
            document_data.head(10),
            x="Document",
            y="Query Count",
            title="Most Frequently Queried Documents",
            text="Query Count"
        )

        fig_documents.update_layout(
            xaxis_title="Document Name",
            yaxis_title="Number of Queries",
            xaxis_tickangle=-30
        )

        st.plotly_chart(
            fig_documents,
            use_container_width=True
        )

        st.dataframe(
            document_data,
            use_container_width=True,
            hide_index=True
        )
