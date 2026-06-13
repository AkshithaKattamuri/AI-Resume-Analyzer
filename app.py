import streamlit as st
import pdfplumber
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression

# ------------------------
# Page Settings
# ------------------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}

.big-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
}

.subtitle {
    font-size: 18px;
    text-align: center;
    color: #94A3B8;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <div class='big-title'>
    🤖 AI Resume Analyzer
    </div>

    <div class='subtitle'>
    Resume Screening • ATS Analysis • Skill Gap Detection • Career Guidance
    </div>
    """,
    unsafe_allow_html=True
)


# ------------------------
# Training Data
# ------------------------

train_data = {
    "Resume": [
        "Python Machine Learning Deep Learning TensorFlow NLP",
        "Python Pandas NumPy Statistics Data Analysis",
        "Machine Learning Scikit Learn Data Visualization",

        "Java Spring Boot REST API MySQL",
        "Java Microservices Hibernate SQL",
        "Node JS Express MongoDB API Development",

        "HTML CSS JavaScript React Bootstrap",
        "React Redux Next JS UI UX",
        "Angular JavaScript TypeScript CSS",

        "AWS Docker Kubernetes CI CD Linux",
        "Azure Jenkins Docker Terraform",
        "Cloud Computing Monitoring Kubernetes",

        "Cybersecurity Network Security Ethical Hacking",
        "Penetration Testing Vulnerability Assessment",

        "Generative AI LLM Prompt Engineering LangChain",
        "OpenAI GPT RAG Vector Database"
    ],

    "Role": [
        "Data Scientist",
        "Data Scientist",
        "Data Scientist",

        "Backend Developer",
        "Backend Developer",
        "Backend Developer",

        "Frontend Developer",
        "Frontend Developer",
        "Frontend Developer",

        "DevOps Engineer",
        "DevOps Engineer",
        "DevOps Engineer",

        "Cybersecurity Analyst",
        "Cybersecurity Analyst",

        "AI Engineer",
        "AI Engineer"
    ]
}

df = pd.DataFrame(train_data)

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["Resume"])

y = df["Role"]

model = LogisticRegression()

model.fit(X, y)

# ------------------------
# PDF Reader
# ------------------------

def extract_text(pdf_file):

    text = ""

    with pdfplumber.open(pdf_file) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + " "

    return text

# ------------------------
# Inputs
# ------------------------

uploaded_file = st.file_uploader(
    "Upload Resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area(
    "Paste Job Description"
)

analyze_button = st.button("🚀 Analyze Resume")

# ------------------------
# Analysis
# ------------------------

if analyze_button:
    if not uploaded_file:
        st.error("please upload a resume.")
    elif not job_description.strip():
        st.error("please paste a job description.")
    else:
        resume_text = extract_text(uploaded_file)

        # Role Prediction

        resume_vector = vectorizer.transform([resume_text])

        predicted_role = model.predict(resume_vector)[0]

        st.subheader("🎯 Predicted Role")

        st.success(predicted_role)

        # Match Score

        documents = [
            resume_text,
            job_description
        ]

        tfidf = TfidfVectorizer()

        tfidf_matrix = tfidf.fit_transform(documents)

        score = cosine_similarity(
            tfidf_matrix[0:1],
            tfidf_matrix[1:2]
        )[0][0]

        match_score = round(score * 100, 2)

        st.progress(min(int(match_score),100))
        if match_score >= 80:
            st.balloons()
            st.success("✅ Excellent Resume Match")
        elif match_score >= 60:
            st.info("👍 Good Resume Match")
        elif match_score >= 40:
            st.warning("⚠️ Average Resume Match")
        else:
            st.error("❌ Poor Resume Match")

    
        st.subheader("📄 Extracted Resume Text")
        st.text_area(
            "Resume Content",
            resume_text[:1000],
            height=200
        )


        st.subheader("📄 Resume Health Check")
        sections = [
            "skills",
            "projects",
            "education",
            "experience"
        ]
        for section in sections:
            if section.lower() in resume_text.lower():
                st.success(f"✅ {section.title()} section found")
            else:
                st.error(f"❌ {section.title()} section missing")
    

        # Missing Skills

        skills = [
            "python",
            "machine learning",
            "sql",
            "azure",
            "tensorflow",
            "deep learning",
            "docker",
            "kubernetes",
            "power bi",
            "pandas"
        ]
        
        resume_lower = resume_text.lower()
        jd_lower = job_description.lower()

        missing_skills = []

        for skill in skills:

            if skill in jd_lower and skill not in resume_lower:

                missing_skills.append(skill)

        st.subheader("⚠️ Missing Skills")
        if missing_skills:
            skills_html=""
            for skill in missing_skills:
            
                skills_html += f"""
                    <span style="
                        background-color:#ff4b4b;
                        color:white;
                        padding:8px;
                        margin:5px;
                        border-radius:8px;
                        display:inline-block;">
                        {skill}
                    </span>
                """
            st.markdown(skills_html , unsafe_allow_html=True)
        else:
            st.success("✅ No major skills missing")
        # Recommendations
        st.subheader("💡 Recommendations")
        if missing_skills:
            st.info(
                "Recommended skills to learn: "
                + ", ".join(missing_skills)
            )
        else:
            st.success(
                "Your resume matches the job requirements well."
            )

        # Download Report
        report = f"""
            Resume Match Report
    
            Predicted Role: {predicted_role}
    
            Match Score: {match_score}%
    
            Missing Skills:
            {', '.join(missing_skills)}
    
            Resume Text:
            {resume_text[:1000]}
        """
        st.download_button(
            label="📥 Download Report",
            data=report,
            file_name="resume_analysis_report.txt",
            mime="text/plain"
        )
    

        st.subheader("🤖 Career Suggestions")

        if predicted_role == "Data Scientist":
            st.info(
                "Learn TensorFlow, Deep Learning, Azure, and MLOps."
            )
        elif predicted_role == "AI Engineer":
            st.info(
                "Learn LangChain, RAG, LLM Fine-tuning, Vector Databases."
            )
        
        elif predicted_role == "Backend Developer":
            st.info(
                "Learn Microservices, Docker, Kubernetes, System Design."
            )
    
        st.subheader("📚 Learning Roadmap")
    
        if missing_skills:
            for i, skill in enumerate(missing_skills, start=1):
                st.write(f"{i}. Learn {skill}")

    
    
        # Chart
        st.subheader("📊 Skill Analysis")
        present_skills=[]
        for skill in skills:
            if skill in resume_lower:
                present_skills.append(skill)
        present = len(present_skills)

        # ATS Score
        st.subheader("🎯 ATS Score")
        ats_score = min(
            100,
            int((match_score *1.5) + (present * 5))
        )
        col1, col2, col3 = st.columns(3)
    
        with col1:
            st.metric(
                "Match Score",
                f"{match_score}%"
            )
        with col2:
            st.metric(
                "ATS Score",
                f"{ats_score}%"
            )

        with col3:
            st.metric(
                "Missing Skills",
                len(missing_skills)
            )

        chart_data = pd.DataFrame({
            "Category": ["Present Skills", "Missing Skills"],
            "Count": [present, len(missing_skills)]
        })
        st.dataframe(chart_data)
        fig, ax = plt.subplots(figsize=(8,5))
        bars = ax.bar(
            chart_data["Category"],
            chart_data["Count"]
        )
        ax.set_title("Skill Comparison")
        ax.set_ylabel("Number of Skills")

        #Add numbers on top of bars

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2,
                height,
                str(int(height)),
                ha='center',
                va='bottom'
            )
        st.pyplot(fig)
        st.markdown("---")
    
        st.markdown(
            """
            ### 👩‍💻 Project Information
        
        
            Built using:
            - Python
            - Streamlit
            - Scikit-Learn
            - NLP
            - PDFPlumber
            - Pandas
        
        
            Developed by Akshitha K
            """
        )
        st.markdown("---")
        st.caption(
            "AI Resume Analyzer & Job Match System | Developed by Akshitha K"
        )