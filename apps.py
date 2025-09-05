import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="Job Market Analysis and Recommendation System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

body {
    background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #2d2d5f 100%);
    color: #f8fafc;
    font-family: 'Inter', sans-serif;
    margin: 0;
    padding: 0;
}

.stApp {
    background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #2d2d5f 100%);
}

.navbar {
    background: linear-gradient(90deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
    padding: 1.2rem 2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 8px 32px rgba(79, 70, 229, 0.3);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    font-weight: 600;
    font-size: 1.1rem;
    margin-bottom: 0;
}

.logo {
    color: #ffffff;
    font-size: 1.6rem;
    font-weight: 800;
    text-shadow: 0 2px 10px rgba(255, 255, 255, 0.2);
}

.nav-links {
    display: flex;
    gap: 2.5rem;
}

.nav-link {
    cursor: pointer;
    color: #e2e8f0;
    transition: all 0.3s ease;
    padding: 0.5rem 1rem;
    border-radius: 25px;
}
.nav-link:hover {
    color: #ffffff;
    background: rgba(255, 255, 255, 0.15);
    transform: translateY(-2px);
}

.hero-section {
    background: linear-gradient(135deg, #4f46e5aa, #7c3aedaa, #ec4899aa);
    text-align: center;
    padding: 6rem 2rem;
    border-radius: 24px;
    margin: 3rem auto;
    max-width: 1000px;
    box-shadow: 0 20px 60px rgba(79, 70, 229, 0.4);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    position: relative;
    overflow: hidden;
}

.hero-section::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: url('data:image/svg+xml,<svg width="60" height="60" viewBox="0 0 60 60" xmlns="http://www.w3.org/2000/svg"><g fill="none" fill-rule="evenodd"><g fill="%23ffffff" fill-opacity="0.05"><circle cx="30" cy="30" r="2"/></g></g></svg>');
    pointer-events: none;
}

.hero-title {
    font-size: 3.5rem;
    font-weight: 900;
    margin-bottom: 1rem;
    color: #ffffff;
    text-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    position: relative;
    z-index: 1;
}

.hero-subtitle {
    font-size: 1.6rem;
    color: #e2e8f0;
    margin-bottom: 2.5rem;
    font-weight: 500;
    position: relative;
    z-index: 1;
}

.feature-badges {
    display: flex;
    justify-content: center;
    gap: 1rem;
    flex-wrap: wrap;
    margin-top: 2rem;
    position: relative;
    z-index: 1;
}

.feature-badge {
    background: rgba(255, 255, 255, 0.2);
    padding: 0.8rem 1.5rem;
    border-radius: 30px;
    color: #ffffff;
    font-weight: 600;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    transition: all 0.3s ease;
}

.feature-badge:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 25px rgba(79, 70, 229, 0.3);
}

.stat-card {
    background: linear-gradient(135deg, #1e293b, #334155);
    border-radius: 20px;
    padding: 2rem 1.5rem;
    text-align: center;
    box-shadow: 0 10px 30px rgba(15, 15, 35, 0.5);
    margin-bottom: 1.5rem;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}

.stat-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #4f46e5, #7c3aed, #ec4899);
}

.stat-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 20px 40px rgba(79, 70, 229, 0.3);
}

.stat-number {
    font-size: 3rem;
    font-weight: 800;
    color: #a855f7;
    text-shadow: 0 2px 10px rgba(168, 85, 247, 0.3);
}

.stat-label {
    font-size: 1.2rem;
    font-weight: 600;
    color: #cbd5e1;
    margin-top: 0.5rem;
}

.search-section {
    margin: 4rem 0 3rem 0;
    text-align: center;
    max-width: 800px;
    margin-left: auto;
    margin-right: auto;
}

.search-title {
    font-size: 2.5rem;
    font-weight: 800;
    color: #f1f5f9;
    margin-bottom: 0.5rem;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
}

.search-subtitle {
    font-size: 1.3rem;
    color: #94a3b8;
    margin-bottom: 2rem;
    font-weight: 500;
}

.stTextInput > div > div > input {
    background: linear-gradient(135deg, #1e293b, #334155) !important;
    border: 2px solid rgba(79, 70, 229, 0.3) !important;
    border-radius: 50px !important;
    padding: 1rem 1.5rem !important;
    font-size: 1.1rem !important;
    color: #f8fafc !important;
    transition: all 0.3s ease !important;
}

.stTextInput > div > div > input:focus {
    border-color: #4f46e5 !important;
    box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.2) !important;
}

.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 1rem 2rem !important;
    font-size: 1.2rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 10px 25px rgba(79, 70, 229, 0.3) !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #3730a3, #6b21a8) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 15px 35px rgba(79, 70, 229, 0.4) !important;
}

.job-card {
    background: linear-gradient(135deg, #1e293b, #334155);
    border-radius: 24px;
    padding: 2rem 2.5rem;
    margin: 2rem 0;
    box-shadow: 0 15px 35px rgba(15, 15, 35, 0.6);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}

.job-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #4f46e5, #7c3aed, #ec4899);
}

.job-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 25px 50px rgba(79, 70, 229, 0.3);
}

.job-title {
    font-weight: 800;
    color: #f8fafc;
    font-size: 1.8rem;
    margin-bottom: 1rem;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
}

.job-meta {
    display: flex;
    gap: 2rem;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 2rem;
    flex-wrap: wrap;
}

.job-meta-item {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(79, 70, 229, 0.1);
    padding: 0.5rem 1rem;
    border-radius: 20px;
    border: 1px solid rgba(79, 70, 229, 0.2);
}

.apply-button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: #ffffff;
    padding: 1rem 2rem;
    border-radius: 30px;
    font-weight: 700;
    text-decoration: none;
    transition: all 0.3s ease;
    display: inline-block;
    box-shadow: 0 10px 25px rgba(79, 70, 229, 0.3);
}

.apply-button:hover {
    background: linear-gradient(135deg, #3730a3, #6b21a8);
    transform: translateY(-2px);
    box-shadow: 0 15px 35px rgba(79, 70, 229, 0.4);
    text-decoration: none;
    color: #ffffff;
}

.similarity-badge {
    background: linear-gradient(135deg, #ec4899, #f97316);
    color: #ffffff;
    padding: 0.8rem 1.5rem;
    border-radius: 25px;
    font-weight: 800;
    box-shadow: 0 5px 15px rgba(236, 72, 153, 0.3);
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
}

.analysis-section {
    margin-top: 4rem;
    margin-bottom: 3rem;
}

.section-title {
    font-size: 2.5rem;
    font-weight: 900;
    color: #f1f5f9;
    border-bottom: 4px solid transparent;
    border-image: linear-gradient(90deg, #4f46e5, #7c3aed, #ec4899) 1;
    padding-bottom: 1rem;
    margin-bottom: 2rem;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
}

.insight-card {
    background: linear-gradient(135deg, #1e293b, #334155);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 10px 30px rgba(15, 15, 35, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.1);
    text-align: center;
    transition: all 0.3s ease;
}

.insight-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 15px 40px rgba(79, 70, 229, 0.2);
}

.no-results {
    background: linear-gradient(135deg, #1e293b, #334155);
    border-radius: 20px;
    padding: 3rem;
    text-align: center;
    margin: 3rem 0;
    border: 1px solid rgba(255, 255, 255, 0.1);
}

.tip-card {
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.1), rgba(124, 58, 237, 0.1));
    border: 1px solid rgba(79, 70, 229, 0.3);
    padding: 1.5rem;
    border-radius: 15px;
    margin: 1rem 0;
    color: #e2e8f0;
    transition: all 0.3s ease;
}

.tip-card:hover {
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.2), rgba(124, 58, 237, 0.2));
    transform: translateX(10px);
}

.footer {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    padding: 3rem;
    color: #94a3b8;
    font-size: 0.95rem;
    text-align: center;
    margin-top: 5rem;
    border-top: 1px solid rgba(255, 255, 255, 0.1);
}

.footer h3 {
    color: #a855f7;
    font-weight: 800;
    margin-bottom: 0.5rem;
    font-size: 1.5rem;
}

.footer p {
    margin: 0.5rem 0 1.5rem 0;
    line-height: 1.6;
}

.footer-links {
    display: flex;
    justify-content: center;
    gap: 2rem;
    margin-bottom: 2rem;
    flex-wrap: wrap;
}

.footer-link {
    text-decoration: none;
    color: #cbd5e1;
    font-weight: 600;
    transition: all 0.3s ease;
    padding: 0.5rem 1rem;
    border-radius: 20px;
}

.footer-link:hover {
    color: #a855f7;
    background: rgba(168, 85, 247, 0.1);
    transform: translateY(-2px);
}

.animate-fade-in {
    animation: fadeInAnimation ease 1.5s;
    animation-iteration-count: 1;
    animation-fill-mode: forwards;
}

@keyframes fadeInAnimation {
    0% {
        opacity: 0;
        transform: translateY(30px);
    }
    100% {
        opacity: 1;
        transform: translateY(0);
    }
}

.pulse {
    animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}

@keyframes pulse {
    0%, 100% {
        opacity: 1;
    }
    50% {
        opacity: .7;
    }
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
}

.stTabs [data-baseweb="tab"] {
    background: linear-gradient(135deg, #1e293b, #334155);
    border: 1px solid rgba(79, 70, 229, 0.3);
    border-radius: 15px;
    color: #cbd5e1;
    font-weight: 600;
    padding: 1rem 2rem;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: #ffffff;
}

/* Spinner styling */
.stSpinner > div {
    border-color: #4f46e5 transparent #7c3aed transparent !important;
}
</style>
""", unsafe_allow_html=True)

DATA_PATH = r"C:\Users\Sukriti Singh\OneDrive\Desktop\Project-8\Streamlit\job_posting.csv"
MODEL_PATH = r"C:\Users\Sukriti Singh\OneDrive\Desktop\Project-8\Streamlit\tfidf_vectorizer.1.pkl"

@st.cache_data
def load_data(filepath):
    try:
        data = pd.read_csv(filepath)
        data.dropna(subset=["job_description"], inplace=True)
        data["job_description"] = data["job_description"].fillna("").astype(str)
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        raise

@st.cache_resource
def load_model(filepath):
    try:
        with open(filepath, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        raise

def recommend_jobs(user_input, tfidf_matrix, vectorizer, data):
    data_copy = data.copy()
    user_query_tfidf = vectorizer.transform([user_input])
    cosine_sim = cosine_similarity(user_query_tfidf, tfidf_matrix).flatten()
    data_copy["similarity_score"] = cosine_sim
    recommended_jobs = (
        data_copy.sort_values(by="similarity_score", ascending=False)
        .head(5)
        .loc[:, ["Cleaned Job Title", "Category", "country", "average_hourly_rate", "link", "similarity_score"]]
    )
    return recommended_jobs

def main():
    st.markdown("""
    <div class="navbar animate-fade-in">
        <div class="logo">🚀 JobSeeker Pro</div>
        <div class="nav-links">
            <span class="nav-link">🏠 Home</span>
            <span class="nav-link">💼 Jobs</span>
            <span class="nav-link">📊 Analytics</span>
            <span class="nav-link">🎯 AI Match</span>
            <span class="nav-link">📞 Contact</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero-section animate-fade-in">
        <h1 class="hero-title">Discover Your Dream Career</h1>
        <p class="hero-subtitle">AI-Powered Job Matching • Real-time Opportunities • Personalized Recommendations</p>
        <div class="feature-badges">
            <span class="feature-badge">🤖 Smart AI Matching</span>
            <span class="feature-badge">⚡ Instant Results</span>
            <span class="feature-badge">🎯 Precision Targeting</span>
            <span class="feature-badge">🌟 Premium Quality</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    try:
        with st.spinner("🔄 Initializing AI-powered job matching system..."):
            data = load_data(DATA_PATH)
            vectorizer = load_model(MODEL_PATH)

        # Statistics Dashboard
        st.markdown('<div class="animate-fade-in">', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{len(data):,}</div>
                <div class="stat-label">💼 Total Opportunities</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            unique_categories = data['Category'].nunique() if 'Category' in data.columns else 0
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{unique_categories}</div>
                <div class="stat-label">🏢 Job Categories</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            unique_countries = data['country'].nunique() if 'country' in data.columns else 0
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{unique_countries}</div>
                <div class="stat-label">🌍 Global Markets</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            avg_salary = data['average_hourly_rate'].mean() if 'average_hourly_rate' in data.columns else 0
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">${avg_salary:.0f}</div>
                <div class="stat-label">💰 Average Rate/hr</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    except Exception as e:
        st.error(f"Failed to load system components: {e}")
        return

    # Search Section
    st.markdown("""
    <div class="search-section animate-fade-in">
        <h2 class="search-title">🔍 Find Your Perfect Match</h2>
        <p class="search-subtitle">Describe your ideal job, skills, or career aspirations and let our AI find the best opportunities for you</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input(
            "",
            placeholder="e.g., Senior Python Developer with React experience, remote work, $80+/hour...",
            help="💡 Pro tip: Be specific about skills, experience level, location preferences, and salary expectations",
            label_visibility="collapsed"
        )
    with col2:
        search_button = st.button("🚀 Find Jobs", type="primary", use_container_width=True)

    # Job Search Results
    if user_input or search_button:
        if user_input.strip():
            with st.spinner("🤖 AI is analyzing thousands of opportunities to find your perfect matches..."):
                tfidf_matrix = vectorizer.transform(data["job_description"])
                recommendations = recommend_jobs(user_input, tfidf_matrix, vectorizer, data)
            
            if not recommendations.empty:
                st.markdown("""
                <div class="analysis-section animate-fade-in">
                    <h2 class="section-title">🎯 Your Personalized Job Matches</h2>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(
                    f"""<div style='text-align: center; color: #e2e8f0; font-size: 1.3rem; margin-bottom: 3rem; padding: 1.5rem; background: linear-gradient(135deg, rgba(79, 70, 229, 0.1), rgba(124, 58, 237, 0.1)); border-radius: 15px; border: 1px solid rgba(79, 70, 229, 0.3);'>
                    🎉 Found <strong style='color: #a855f7;'>{len(recommendations)}</strong> exceptional opportunities matching: <em style='color: #cbd5e1;'>"{user_input}"</em>
                    </div>""",
                    unsafe_allow_html=True
                )

                for idx, (_, row) in enumerate(recommendations.iterrows(), 1):
                    similarity_percentage = round(row['similarity_score'] * 100, 1)
                    
                    # Color coding based on match percentage
                    if similarity_percentage >= 80:
                        match_emoji = "🏆"
                        match_color = "#10b981"
                    elif similarity_percentage >= 60:
                        match_emoji = "🥈"
                        match_color = "#f59e0b"
                    else:
                        match_emoji = "🥉"
                        match_color = "#6b7280"
                    
                    st.markdown(f"""
                    <div class="job-card animate-fade-in" style="animation-delay: {idx * 0.1}s;">
                        <div class="job-title">{match_emoji} #{idx} {row['Cleaned Job Title']}</div>
                        <div class="job-meta">
                            <div class="job-meta-item">📂 {row['Category']}</div>
                            <div class="job-meta-item">🌍 {row['country']}</div>
                            <div class="job-meta-item">💰 ${row['average_hourly_rate']}/hour</div>
                        </div>
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 2rem; flex-wrap: wrap; gap: 1rem;">
                            <a href="{row['link']}" target="_blank" class="apply-button">
                                📋 View Full Details & Apply
                            </a>
                            <div class="similarity-badge">
                                🎯 {similarity_percentage}% Perfect Match
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Quick Insights Section
                st.markdown("""
                <div class="analysis-section">
                    <h3 class="section-title">📊 Quick Market Insights</h3>
                </div>
                """, unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    avg_rate = recommendations['average_hourly_rate'].mean()
                    st.markdown(f"""
                    <div class="insight-card">
                        <div class="stat-number" style="font-size: 2.5rem;">${avg_rate:.2f}</div>
                        <div class="stat-label">💼 Average Match Rate</div>
                        <div style="margin-top: 1rem; font-size: 0.9rem; color: #94a3b8;">
                            Based on your search criteria
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    top_category = recommendations['Category'].mode().iloc[0] if not recommendations['Category'].mode().empty else "N/A"
                    st.markdown(f"""
                    <div class="insight-card">
                        <div class="stat-number" style="font-size: 1.8rem; color: #ec4899;">{top_category}</div>
                        <div class="stat-label">🏢 Trending Category</div>
                        <div style="margin-top: 1rem; font-size: 0.9rem; color: #94a3b8;">
                            Most common in your matches
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    best_match = f"{recommendations.iloc[0]['similarity_score'] * 100:.1f}%"
                    st.markdown(f"""
                    <div class="insight-card">
                        <div class="stat-number" style="font-size: 2.5rem; color: #10b981;">{best_match}</div>
                        <div class="stat-label">🎯 Best Match Score</div>
                        <div style="margin-top: 1rem; font-size: 0.9rem; color: #94a3b8;">
                            Your top recommendation
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            else:
                st.markdown("""
                <div class="no-results animate-fade-in">
                    <h3 style="color: #a855f7; font-size: 2rem; margin-bottom: 1rem;">🤔 No Perfect Matches Found</h3>
                    <p style="color: #cbd5e1; font-size: 1.2rem; margin-bottom: 2rem;">Don't worry! Let's optimize your search strategy:</p>
                    <div style="max-width: 600px; margin: 0 auto;">
                        <div class="tip-card">
                            <strong>💡 Broaden Your Keywords:</strong> Try general terms like "developer", "manager", or "analyst"
                        </div>
                        <div class="tip-card">
                            <strong>🔍 Check Your Spelling:</strong> Verify keywords and try alternative terms
                        </div>
                        <div class="tip-card">
                            <strong>🌟 Focus on Skills:</strong> Include technical skills and tools you know
                        </div>
                        <div class="tip-card">
                            <strong>🎯 Be More Specific:</strong> Add experience level, industry, or location preferences
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align: center; color: #cbd5e1; font-size: 1.3rem; margin: 3rem 0; padding: 2rem; background: linear-gradient(135deg, rgba(79, 70, 229, 0.1), rgba(124, 58, 237, 0.1)); border-radius: 15px; border: 1px solid rgba(79, 70, 229, 0.3);">
                🚀 Enter your dream job description above to get AI-powered recommendations instantly!
            </div>
            """, unsafe_allow_html=True)

    # Market Analysis Section
    if st.button("📈 Show Market Analysis", type="secondary"):
        st.markdown("""
        <div class="analysis-section">
            <h2 class="section-title">📈 Job Market Intelligence</h2>
        </div>
        """, unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["📊 Top Categories", "🌍 Geographic Distribution", "💰 Salary Analytics"])
        
        with tab1:
            if 'Category' in data.columns:
                category_counts = data['Category'].value_counts().head(10)
                fig = px.bar(
                    x=category_counts.values,
                    y=category_counts.index,
                    orientation='h',
                    title="Most In-Demand Job Categories",
                    color=category_counts.values,
                    color_continuous_scale=[[0, '#4f46e5'], [0.5, '#7c3aed'], [1, '#ec4899']],
                    labels={'x': 'Number of Jobs', 'y': 'Category'}
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(family="Inter", color="#f8fafc", size=12),
                    title_font=dict(size=20, color="#f1f5f9"),
                    height=600
                )
                fig.update_traces(
                    marker_line_color='rgba(255,255,255,0.1)',
                    marker_line_width=1
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            if 'country' in data.columns:
                country_counts = data['country'].value_counts().head(15)
                fig = px.pie(
                    values=country_counts.values,
                    names=country_counts.index,
                    title="Jobs by Country Distribution",
                    color_discrete_sequence=['#4f46e5', '#7c3aed', '#ec4899', '#f97316', '#10b981', '#06b6d4', '#8b5cf6']
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(family="Inter", color="#f8fafc", size=12),
                    title_font=dict(size=20, color="#f1f5f9"),
                    height=600
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            if 'average_hourly_rate' in data.columns:
                fig = px.histogram(
                    data,
                    x='average_hourly_rate',
                    nbins=30,
                    title="Salary Distribution (Hourly Rates)",
                    color_discrete_sequence=['#4f46e5']
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(family="Inter", color="#f8fafc", size=12),
                    title_font=dict(size=20, color="#f1f5f9"),
                    xaxis_title="Hourly Rate ($)",
                    yaxis_title="Number of Jobs",
                    height=600
                )
                st.plotly_chart(fig, use_container_width=True)

    # Footer
    st.markdown("""
    <div class="footer animate-fade-in">
        <div class="footer-content">
            <h3>💻 Built by Sukriti Singh Choudhary</h3>
            <p>Powered by NextHikes IT Solutions • Advanced AI Technology • Real-time Job Matching • Global Opportunities</p>
            <p style="font-size: 0.9rem; color: #64748b;">Transforming careers through intelligent job discovery and personalized recommendations</p>
        </div>
        <div class="footer-links">
            <a href="#" class="footer-link">🏠 Home</a>
            <a href="#" class="footer-link">💼 Browse Jobs</a>
            <a href="#" class="footer-link">📊 Market Insights</a>
            <a href="#" class="footer-link">📧 Contact Us</a>
            <a href="#" class="footer-link">🔒 Privacy Policy</a>
            <a href="#" class="footer-link">📋 Terms of Service</a>
        </div>
        <div style="margin-top: 2rem; padding-top: 2rem; border-top: 1px solid rgba(255, 255, 255, 0.1);">
            <p style="color: #64748b; font-size: 0.9rem;">
                © 2025 JobSeeker Pro. All rights reserved. | Made with ❤️ for job seekers worldwide
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()