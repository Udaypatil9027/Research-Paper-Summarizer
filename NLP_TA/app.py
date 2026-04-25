import streamlit as st
import tempfile
import os
from pdf_processor import extract_text_from_pdf
from summarizer import ResearchPaperSummarizer
import time

# Page configuration
st.set_page_config(
    page_title="Research Paper Summarizer",
    page_icon="📚",
    layout="wide"
)

# Title and description
st.title("📚 Research Paper Summarizer")
st.markdown("""
    Upload a research paper PDF and get an AI-generated summary using state-of-the-art 
    **hybrid extractive-abstractive summarization**.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    summary_type = st.selectbox(
        "Summary Type",
        ["Hybrid (Recommended)", "Abstractive Only", "Extractive Only"]
    )
    
    summary_length = st.slider(
        "Summary Length",
        min_value=100,
        max_value=500,
        value=250,
        step=50
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This system uses:
    1. **Extractive**: Sentence scoring with semantic similarity
    2. **Abstractive**: BART transformer model
    3. **Hybrid**: Best of both approaches
    """)

# Main content - File upload
uploaded_file = st.file_uploader(
    "Upload Research Paper (PDF)",
    type=["pdf"],
    help="Upload a PDF of a research paper, thesis, or academic article"
)

if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    # Extract text from PDF
    with st.spinner("📄 Extracting text from PDF..."):
        paper_data = extract_text_from_pdf(tmp_path)
    
    st.success(f"✅ Successfully extracted {paper_data['word_count']} words")
    
    # Display paper info
    with st.expander("📑 Paper Information"):
        st.write(f"**Word Count:** {paper_data['word_count']}")
        st.write(f"**Pages:** {len(paper_data['pages'])}")
        if paper_data['sections']:
            st.write("**Detected Sections:**", ", ".join(paper_data['sections'].keys()))
    
    # Initialize summarizer
    @st.cache_resource
    def load_summarizer():
        return ResearchPaperSummarizer()
    
    summarizer = load_summarizer()
    
    # Generate summary button
    if st.button("✨ Generate Summary", type="primary", use_container_width=True):
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            if summary_type == "Hybrid (Recommended)":
                status_text.text("🔄 Running hybrid summarization...")
                progress_bar.progress(30)
                
                summary = summarizer.hybrid_summarize(
                    paper_data['full_text'],
                    max_summary_length=summary_length
                )
                
            elif summary_type == "Abstractive Only":
                status_text.text("🤖 Generating abstractive summary with BART...")
                progress_bar.progress(30)
                
                # Truncate for token limit
                text = paper_data['full_text']
                text = text[:5000]
                summary = summarizer.abstractive_summarize(text, summary_length)
                
            else:  # Extractive Only
                status_text.text("📝 Extracting key sentences...")
                progress_bar.progress(30)
                
                sentences = summarizer.extractive_summarize(
                    paper_data['full_text'],
                    num_sentences=min(15, summary_length // 20)
                )
                summary = " ".join(sentences)
            
            progress_bar.progress(100)
            status_text.text("✅ Summary generated!")
            time.sleep(0.5)
            status_text.empty()
            progress_bar.empty()
            
            # Display results
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("📝 Generated Summary")
                st.write(summary)
                
                # Download button
                st.download_button(
                    label="💾 Download Summary",
                    data=summary,
                    file_name="paper_summary.txt",
                    mime="text/plain"
                )
            
            with col2:
                st.subheader("📊 Statistics")
                st.metric("Original Length", f"{paper_data['word_count']} words")
                st.metric("Summary Length", f"{len(summary.split())} words")
                compression = (1 - len(summary.split()) / paper_data['word_count']) * 100
                st.metric("Compression Ratio", f"{compression:.1f}%")
                
        except Exception as e:
            st.error(f"Error generating summary: {str(e)}")
            st.info("Try using a shorter paper or a different summary type.")
    
    # Clean up temp file
    os.unlink(tmp_path)
else:
    # Show example when no file uploaded
    st.info("👈 Please upload a research paper PDF to get started!")
    
    with st.expander("📖 How it works"):
        st.markdown("""
        ### Hybrid Summarization Pipeline
        
        1. **Text Extraction**: Extracts and cleans text from PDF
        2. **Sentence Scoring**: Uses semantic similarity to rank important sentences
        3. **Extractive Selection**: Picks key sentences while maintaining context
        4. **Abstractive Generation**: BART model rewrites and condenses the content
        5. **Final Output**: A coherent, informative summary
        
        ### Tips for Best Results
        - Use well-formatted PDFs with selectable text
        - Papers with clear section headings work best
        - Typical research papers (10-30 pages) are ideal
        """)

# Footer
st.markdown("---")
st.markdown(
    "Built with ❤️ using BART, Sentence Transformers, and Streamlit | "
    "For educational purposes"
)