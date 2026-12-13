
import streamlit as st
import pdfplumber
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def render_document_browser():

    st.header("📁 Financial Document Browser")

    st.write(
        "Browse the PDF documents available in the knowledge base."
    )

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        st.info("No PDF documents found in the data folder.")
        return

    st.write(f"**Total PDF documents:** {len(pdf_files)}")

    for pdf_file in pdf_files:

        with st.expander(f"📄 {pdf_file.name}"):

            try:
                with pdfplumber.open(pdf_file) as pdf:

                    st.write(f"**Document:** {pdf_file.name}")
                    st.write(f"**Document type:** PDF")
                    st.write(f"**Total pages:** {len(pdf.pages)}")

                    st.divider()

                    st.subheader("Document Preview")

                    preview_pages = min(3, len(pdf.pages))

                    for page_number in range(preview_pages):

                        page = pdf.pages[page_number]
                        text = page.extract_text() or ""

                        st.markdown(
                            f"**Page {page_number + 1}**"
                        )

                        if text.strip():
                            st.text(text[:1000])
                        else:
                            st.caption(
                                "No extractable text on this page."
                            )

                        st.divider()

            except Exception as error:
                st.error(
                    f"Unable to read {pdf_file.name}: {error}"
                )
