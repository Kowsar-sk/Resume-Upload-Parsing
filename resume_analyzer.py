
import streamlit as st
import pdfplumber
import fitz  # PyMuPDF
import docx
import os
import tempfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_text_pdfplumber(file_path):
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except Exception:
        text = ""
    return text

def extract_text_pymupdf(file_path):
    text = ""
    try:
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
    except Exception:
        text = ""
    return text

def extract_text_docx(file_path):
    text = ""
    try:
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            text += para.text + "\n"
    except Exception:
        text = ""
    return text

def detect_sections(text):
    sections = {
        "Contact Info": "",
        "Summary/Objective": "",
        "Skills": "",
        "Experience": "",
        "Education": "",
        "Certifications": ""
    }

    lines = text.splitlines()
    current_section = None
    section_keywords = {
        "Contact Info": ["contact", "email", "phone"],
        "Summary/Objective": ["summary", "objective", "profile"],
        "Skills": ["skills", "technologies", "tools"],
        "Experience": ["experience", "employment", "work history"],
        "Education": ["education", "academic", "degree"],
        "Certifications": ["certification", "certifications", "courses"]
    }

    for line in lines:
        line_lower = line.lower()
        found_section = False
        for section, keywords in section_keywords.items():
            if any(keyword in line_lower for keyword in keywords):
                current_section = section
                found_section = True
                break
        if found_section:
            continue
        if current_section:
            sections[current_section] += line + "\n"

    return sections

def compute_fit_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer().fit_transform([resume_text, jd_text])
    vectors = vectorizer.toarray()
    score = cosine_similarity([vectors[0]], [vectors[1]])[0][0]
    return round(score * 100, 2)

# Streamlit UI
st.title("GenAI-Powered Resume Analyzer")

uploaded_resume = st.file_uploader("Upload Resume (PDF or DOCX)", type=["pdf", "docx"])
uploaded_jd = st.file_uploader("Optional: Upload Job Description (PDF or DOCX)", type=["pdf", "docx"])

if uploaded_resume:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_resume.name)[1]) as tmp:
        tmp.write(uploaded_resume.read())
        resume_path = tmp.name

    if uploaded_resume.name.endswith(".pdf"):
        resume_text = extract_text_pdfplumber(resume_path)
        if not resume_text:
            resume_text = extract_text_pymupdf(resume_path)
    elif uploaded_resume.name.endswith(".docx"):
        resume_text = extract_text_docx(resume_path)
    else:
        resume_text = ""

    st.subheader("Extracted Resume Text")
    st.text_area("Resume Content", resume_text, height=300)

    st.subheader("Detected Resume Sections")
    sections = detect_sections(resume_text)
    for section, content in sections.items():
        st.markdown(f"**{section}**")
        st.text_area(f"{section}", content, height=150)

    if uploaded_jd:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_jd.name)[1]) as tmp_jd:
            tmp_jd.write(uploaded_jd.read())
            jd_path = tmp_jd.name

        if uploaded_jd.name.endswith(".pdf"):
            jd_text = extract_text_pdfplumber(jd_path)
            if not jd_text:
                jd_text = extract_text_pymupdf(jd_path)
        elif uploaded_jd.name.endswith(".docx"):
            jd_text = extract_text_docx(jd_path)
        else:
            jd_text = ""

        st.subheader("Extracted Job Description")
        st.text_area("Job Description Content", jd_text, height=300)

        fit_score = compute_fit_score(resume_text, jd_text)
        st.success(f"Fit Score: {fit_score}%")
