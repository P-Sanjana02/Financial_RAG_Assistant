
import streamlit as st
import sys
import re
from pathlib import Path


# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# IMPORTS
# --------------------------------------------------

from src.rag_pipeline import RAGPipeline
from src.logger import log_query

from document_browser import render_document_browser
from analytics import render_analytics_dashboard


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Financial RAG Assistant",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📊 Financial Document RAG Assistant")

st.caption(
    "AI-powered financial document question-answering system"
)

st.warning(
    "AI outputs are for informational purposes only "
    "and must be verified against the original document."
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "rag" not in st.session_state:
    st.session_state.rag = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "💬 Chat Assistant",
        "📁 Document Browser",
        "📊 Analytics Dashboard"
    ]
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.subheader("Settings")

if st.sidebar.button("🗑️ Clear Conversation"):

    st.session_state.messages = []

    st.rerun()


# --------------------------------------------------
# CHAT ASSISTANT
# --------------------------------------------------

if page == "💬 Chat Assistant":

    st.header("💬 Financial Chat Assistant")

    # Initialize RAG pipeline
    if st.session_state.rag is None:

        with st.spinner(
            "Initializing Financial RAG Assistant..."
        ):

            try:
                st.session_state.rag = RAGPipeline()

            except Exception as error:

                st.error(
                    f"Unable to initialize RAG pipeline: {error}"
                )

                st.stop()

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # User input
    question = st.chat_input(
        "Ask a question about your financial documents..."
    )

    if question:

        # Display user question
        with st.chat_message("user"):

            st.markdown(question)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Searching documents and generating answer..."):

                try:

                    answer = st.session_state.rag.ask(question)

                except Exception as error:

                    answer = (
                        "Unable to process your question. "
                        "Please try again."
                    )

                    st.error(f"RAG error: {error}")

                # Extract citations
                sources = re.findall(
                    r"\[[^\[\]]+,\s*Page\s+\d+\]",
                    answer
                )

                # Log query
                try:

                    log_query(
                        question,
                        answer,
                        sources
                    )

                except Exception as error:

                    st.warning(
                        f"Unable to save query logs: {error}"
                    )

                # Display answer
                st.markdown(answer)

                # Citation expander
                if sources:

                    with st.expander("📚 View Sources"):

                        for source in sources:

                            st.write(f"• {source}")

        # Save assistant response
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )


# --------------------------------------------------
# DOCUMENT BROWSER
# --------------------------------------------------

elif page == "📁 Document Browser":

    render_document_browser()


# --------------------------------------------------
# ANALYTICS DASHBOARD
# --------------------------------------------------

elif page == "📊 Analytics Dashboard":

    render_analytics_dashboard()
