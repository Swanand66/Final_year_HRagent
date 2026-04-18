import streamlit as st
import os
import tempfile
import pandas as pd
from src.agent import ResumeAgent
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Resume Matcher",
    page_icon="📄",
    layout="wide",
)

# Custom CSS for premium look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #0056b3;
        border-color: #0056b3;
    }
    .header-container {
        padding: 2rem;
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .stats-container {
        display: flex;
        justify-content: space-around;
        padding: 1rem;
        background-color: white;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
    }
    .stat-card {
        text-align: center;
    }
    .stat-value {
        font-size: 2rem;
        font-weight: bold;
        color: #007bff;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #6c757d;
        text-transform: uppercase;
    }
</style>
""", unsafe_allow_html=True)

# App Header
st.markdown("""
<div class="header-container">
    <h1>🚀 AI Resume Matcher</h1>
    <p>Rank and analyze resumes against your job description using Google Gemini</p>
</div>
""", unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input("Gemini API Key", value=os.getenv("GOOGLE_API_KEY", ""), type="password")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    
    model_choice = st.selectbox(
        "Select Model",
        ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-pro"],
        index=2
    )
    
    st.divider()
    st.info("This tool uses TF-IDF for initial screening and Gemini for deep extraction.")

# Main content area
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📋 Job Description")
    jd_text = st.text_area("Paste the job description here...", height=300)

with col2:
    st.subheader("📁 Upload Resumes")
    uploaded_files = st.file_uploader(
        "Upload PDF or DOCX resumes",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.success(f"{len(uploaded_files)} resumes uploaded successfully!")

# Action button
if st.button("🔍 Analyze and Rank Resumes"):
    if not api_key:
        st.error("Please provide a Gemini API Key in the sidebar.")
    elif not jd_text:
        st.error("Please provide a job description.")
    elif not uploaded_files:
        st.error("Please upload at least one resume.")
    else:
        with st.spinner("Analyzing resumes... this may take a moment."):
            # Create temporary directory for uploaded files
            with tempfile.TemporaryDirectory() as temp_dir:
                resume_paths = []
                for uploaded_file in uploaded_files:
                    temp_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    resume_paths.append(temp_path)
                
                # Initialize Agent
                agent = ResumeAgent(
                    job_description=jd_text,
                    llm_model=model_choice,
                    output_file="analysis_results.xlsx"
                )
                
                if agent.initialize():
                    # Process Resumes
                    results = agent.analyze_resumes(resume_paths)
                    
                    if results:
                        st.session_state['results'] = results
                        st.success("Analysis complete!")
                    else:
                        st.error("No results generated. Please check your resumes.")
                else:
                    st.error("Failed to initialize LLM. Please check your API key.")

# Results display
if 'results' in st.session_state:
    results = st.session_state['results']
    
    # Filter out errors for display stats
    valid_results = [r for r in results if r.get('Rank', -1) != -1]
    
    st.divider()
    st.subheader("📊 Analysis Results")
    
    # Stats cards
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{len(results)}</div><div class="stat-label">Total Resumes</div></div>""", unsafe_allow_html=True)
    with s2:
        top_score = max([r.get('Cosine Similarity', 0) for r in valid_results]) if valid_results else 0
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{top_score:.2f}</div><div class="stat-label">Top Match Score</div></div>""", unsafe_allow_html=True)
    with s3:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{model_choice}</div><div class="stat-label">Model Used</div></div>""", unsafe_allow_html=True)
    
    st.write("")
    
    # Create DataFrame for display
    df = pd.DataFrame(results)
    
    # Data display with tabs for detailed view
    tab1, tab2 = st.tabs(["🏆 Rankings", "📝 Detailed Extraction"])
    
    with tab1:
        display_df = df[['Rank', 'File', 'Cosine Similarity']].copy()
        display_df['Cosine Similarity'] = display_df['Cosine Similarity'].map(lambda x: f"{x:.4f}")
        st.dataframe(display_df, use_container_width=True)
        
        # Download button
        output_file = "resume_analysis.xlsx"
        df.to_excel(output_file, index=False)
        with open(output_file, "rb") as f:
            st.download_button(
                label="📥 Download Results as Excel",
                data=f,
                file_name="HR_Resume_Analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            
    with tab2:
        for idx, row in df.iterrows():
            with st.expander(f"Resumé: {row['File']} (Rank: {row['Rank']})"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**🎓 Education**")
                    st.info(row['Education'])
                with c2:
                    st.markdown("**💼 Experience**")
                    st.info(row['Experience'])
                st.markdown("**🏗️ Projects**")
                st.info(row['Projects'])

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #6c757d;'>Built with ❤️ using Streamlit and Gemini</p>", unsafe_allow_html=True)
