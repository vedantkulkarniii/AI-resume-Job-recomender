import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import tempfile
from io import BytesIO
import base64

# Import our custom modules
from src.data_preprocessing import DataPreprocessor
from src.resume_parser import ResumeParser
from src.skill_gap import SkillGapAnalyzer
from src.career_recommender import CareerRecommender
from src.salary_prediction import SalaryPredictor
from src.clustering import StudentClustering
from src.roadmap_generator import LearningRoadmapGenerator

# Initialize session state
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'Home'
if 'student_data' not in st.session_state:
    st.session_state.student_data = {}
if 'resume_skills' not in st.session_state:
    st.session_state.resume_skills = []
if 'career_recommendation' not in st.session_state:
    st.session_state.career_recommendation = None
if 'skill_gap_report' not in st.session_state:
    st.session_state.skill_gap_report = None
if 'salary_prediction' not in st.session_state:
    st.session_state.salary_prediction = None
if 'learning_roadmap' not in st.session_state:
    st.session_state.learning_roadmap = None

# Set page config
st.set_page_config(
    page_title="AI Career & Skill Recommendation System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .skill-bar {
        height: 20px;
        background-color: #e9ecef;
        border-radius: 10px;
        margin: 0.5rem 0;
        overflow: hidden;
    }
    .skill-bar-fill {
        height: 100%;
        background-color: #1f77b4;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize modules
@st.cache_resource
def load_modules():
    dp = DataPreprocessor()
    rp = ResumeParser()
    sga = SkillGapAnalyzer()
    cr = CareerRecommender()
    sp = SalaryPredictor()
    sc = StudentClustering()
    lrg = LearningRoadmapGenerator()
    
    # Load data
    jobs_df = dp.load_and_clean_data('data/jobs.csv')
    students_df = dp.load_and_clean_data('data/students.csv')
    skills_mapping_df = pd.read_csv('data/skills_mapping.csv')
    
    # Load skills mapping for skill gap analyzer
    sga.load_skills_mapping('data/skills_mapping.csv')
    
    # Train models (this is simplified - in practice you'd load pre-trained models)
    try:
        # Train career recommender
        cr.train_model(students_df, jobs_df)
    except:
        pass  # Handle case where training fails
    
    try:
        # Train salary predictor
        sp.train_model(jobs_df)
    except:
        pass  # Handle case where training fails
    
    try:
        # Fit clustering
        cluster_labels, pca_features = sc.fit_clustering(students_df)
    except:
        pass  # Handle case where clustering fails
    
    return dp, rp, sga, cr, sp, sc, lrg, jobs_df, students_df, skills_mapping_df

# Load modules and data
try:
    dp, rp, sga, cr, sp, sc, lrg, jobs_df, students_df, skills_mapping_df = load_modules()
except Exception as e:
    st.error(f"Error loading modules: {e}")
    st.stop()

# Navigation function
def navigate_to(page):
    st.session_state.current_page = page

# Sidebar navigation
st.sidebar.title("Career AI System")
st.sidebar.markdown("---")

# Navigation buttons
nav_options = {
    "Home": "🏠",
    "Student Profile": "👤",
    "Resume Upload": "📄",
    "Career Recommendation": "🎯",
    "Skill Gap Report": "📊",
    "Salary Prediction": "💰",
    "Learning Roadmap": "🗺️",
    "Admin Dashboard": "⚙️"
}

for page, icon in nav_options.items():
    if st.sidebar.button(f"{icon} {page}", key=f"nav_{page}"):
        navigate_to(page)

st.sidebar.markdown("---")
st.sidebar.info("AI-Powered Career & Skill Recommendation System")

# Main content based on current page
if st.session_state.current_page == "Home":
    st.markdown('<h1 class="main-header">AI-Powered Smart Career & Skill Recommendation System</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image("https://cdn.pixabay.com/photo/2017/03/16/20/12/brain-2149776_960_720.png", 
                caption="AI-Powered Career Guidance", use_column_width=True)
        
    with col2:
        st.subheader("About This System")
        st.write("""
        This AI-powered system helps students and professionals discover their ideal career paths 
        based on their skills, experience, and interests.
        
        ### Features:
        - **Career Recommendation**: Get personalized career suggestions
        - **Skill Gap Analysis**: Identify missing skills for your dream job
        - **Salary Prediction**: Estimate potential earnings
        - **Learning Roadmaps**: Get personalized learning paths
        - **Resume Parsing**: Extract skills from your resume automatically
        """)
        
        st.info("💡 Get started by navigating to 'Student Profile' or 'Resume Upload' section!")
    
    st.markdown("---")
    st.subheader("How It Works")
    
    steps = [
        ("Student Profile", "Enter your details, skills, and career preferences"),
        ("Skill Analysis", "Our AI analyzes your current skill set"),
        ("Career Match", "Get personalized career recommendations"),
        ("Gap Analysis", "Identify skills needed for your target role"),
        ("Learning Path", "Receive a personalized learning roadmap")
    ]
    
    for i, (step, desc) in enumerate(steps, 1):
        st.markdown(f"**Step {i}: {step}** - {desc}")

elif st.session_state.current_page == "Student Profile":
    st.markdown('<h1 class="main-header">Student Profile</h1>', unsafe_allow_html=True)
    
    st.subheader("Enter Your Information")
    
    with st.form("student_profile_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            name = st.text_input("Full Name", value=st.session_state.student_data.get('name', ''))
            age = st.number_input("Age", min_value=16, max_value=100, value=st.session_state.student_data.get('age', 20))
            university = st.text_input("University/College", value=st.session_state.student_data.get('university', ''))
            major = st.selectbox("Major/Field of Study", 
                               options=['Computer Science', 'Data Science', 'Software Engineering', 
                                       'Information Technology', 'Electrical Engineering', 'Mechanical Engineering',
                                       'Mathematics', 'Statistics', 'Other'],
                               index=['Computer Science', 'Data Science', 'Software Engineering', 
                                     'Information Technology', 'Electrical Engineering', 'Mechanical Engineering',
                                     'Mathematics', 'Statistics', 'Other'].index(
                                         st.session_state.student_data.get('major', 'Computer Science')
                                     ) if st.session_state.student_data.get('major', 'Computer Science') in 
                                         ['Computer Science', 'Data Science', 'Software Engineering', 
                                         'Information Technology', 'Electrical Engineering', 'Mechanical Engineering',
                                         'Mathematics', 'Statistics', 'Other'] else 0)
        
        with col2:
            current_skills = st.text_area("Current Skills (comma-separated)", 
                                        value=st.session_state.student_data.get('current_skills', ''),
                                        placeholder="e.g., Python, Java, JavaScript, React, SQL, Machine Learning")
            experience_level = st.selectbox("Experience Level", 
                                          options=['Beginner', 'Mid Level', 'Senior Level'],
                                          index=['Beginner', 'Mid Level', 'Senior Level'].index(
                                              st.session_state.student_data.get('experience_level', 'Beginner')
                                          ) if st.session_state.student_data.get('experience_level', 'Beginner') in 
                                              ['Beginner', 'Mid Level', 'Senior Level'] else 0)
            preferred_location = st.text_input("Preferred Job Location", 
                                             value=st.session_state.student_data.get('preferred_location', ''))
        
        submitted = st.form_submit_button("Save Profile")
        
        if submitted:
            st.session_state.student_data = {
                'name': name,
                'age': age,
                'university': university,
                'major': major,
                'current_skills': current_skills,
                'experience_level': experience_level,
                'preferred_location': preferred_location
            }
            
            st.success("Profile saved successfully!")
            st.balloons()

    # Display saved profile
    if st.session_state.student_data:
        st.markdown("---")
        st.subheader("Your Profile")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Name:** {st.session_state.student_data.get('name', 'Not provided')}")
            st.write(f"**Age:** {st.session_state.student_data.get('age', 'Not provided')}")
            st.write(f"**University:** {st.session_state.student_data.get('university', 'Not provided')}")
        
        with col2:
            st.write(f"**Major:** {st.session_state.student_data.get('major', 'Not provided')}")
            st.write(f"**Experience Level:** {st.session_state.student_data.get('experience_level', 'Not provided')}")
            st.write(f"**Preferred Location:** {st.session_state.student_data.get('preferred_location', 'Not provided')}")
        
        if st.session_state.student_data.get('current_skills'):
            st.write("**Current Skills:**")
            skills_list = [skill.strip() for skill in st.session_state.student_data['current_skills'].split(',')]
            st.write(', '.join(skills_list))

elif st.session_state.current_page == "Resume Upload":
    st.markdown('<h1 class="main-header">Resume Upload & Analysis</h1>', unsafe_allow_html=True)
    
    st.subheader("Upload Your Resume")
    st.write("Upload a PDF resume to automatically extract skills and experience")
    
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name
        
        try:
            # Parse resume
            with st.spinner("Analyzing your resume..."):
                resume_data = rp.parse_resume(temp_path)
            
            # Display extracted information
            st.success("Resume analyzed successfully!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Extracted Skills:**")
                if resume_data['skills']:
                    for skill in resume_data['skills']:
                        st.write(f"- {skill}")
                    
                    # Save skills to session state
                    st.session_state.resume_skills = resume_data['skills']
                else:
                    st.write("No skills detected. Please add skills manually in the Student Profile section.")
            
            with col2:
                st.write("**Education:**")
                if resume_data['education']:
                    for edu in resume_data['education']:
                        st.write(f"- {edu}")
                else:
                    st.write("No education information detected")
                
                st.write("**Experience Years:**")
                st.write(resume_data['experience_years'] if resume_data['experience_years'] > 0 else "Not specified")
            
            # Auto-populate student profile if empty
            if not st.session_state.student_data:
                st.session_state.student_data = {
                    'current_skills': ', '.join(resume_data['skills']) if resume_data['skills'] else '',
                    'experience_level': 'Beginner' if resume_data['experience_years'] < 2 else 'Mid Level' if resume_data['experience_years'] < 5 else 'Senior Level'
                }
                st.info("Your profile has been auto-populated with resume information. You can update it in the Student Profile section.")
        
        except Exception as e:
            st.error(f"Error processing resume: {e}")
        finally:
            # Clean up temporary file
            os.unlink(temp_path)
    
    st.info("💡 Tip: Make sure your resume is in standard format with clear sections for skills, experience, and education.")

elif st.session_state.current_page == "Career Recommendation":
    st.markdown('<h1 class="main-header">Career Recommendation</h1>', unsafe_allow_html=True)
    
    if not st.session_state.student_data and not st.session_state.resume_skills:
        st.warning("Please complete your Student Profile or upload a resume first.")
        st.stop()
    
    # Combine skills from profile and resume if available
    all_skills = []
    if st.session_state.student_data.get('current_skills'):
        all_skills.extend([s.strip() for s in st.session_state.student_data['current_skills'].split(',')])
    if st.session_state.resume_skills:
        all_skills.extend(st.session_state.resume_skills)
    
    all_skills = list(set(all_skills))  # Remove duplicates
    
    if not all_skills:
        st.warning("No skills found. Please add skills in your profile or upload a resume.")
        st.stop()
    
    with st.spinner("Generating career recommendations..."):
        try:
            # Create a temporary student record for prediction
            temp_student = st.session_state.student_data.copy()
            temp_student['current_skills'] = ', '.join(all_skills)
            
            # Get career recommendation
            career_rec = cr.predict_career(temp_student)
            st.session_state.career_recommendation = career_rec
            
            # Display recommendation
            st.subheader("Your Top Career Recommendations")
            
            # Main recommendation
            st.markdown(f"### 🎯 Recommended Career: {career_rec['predicted_career']}")
            st.markdown(f"**Confidence:** {career_rec['confidence']:.2%}")
            
            # Top 3 recommendations
            st.subheader("Top 3 Career Options")
            for i, (career, prob) in enumerate(career_rec['top_predictions'][:3], 1):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"{i}. **{career}**")
                with col2:
                    st.write(f"{prob:.2%}")
        
        except Exception as e:
            st.error(f"Error generating recommendations: {e}")
    
    # Show skill requirements for recommended career
    if st.session_state.career_recommendation:
        recommended_career = st.session_state.career_recommendation['predicted_career']
        required_skills = lrg.generate_career_specific_roadmap(
            recommended_career, 
            [],  # We'll get this from skill gap analysis
            all_skills
        )
        
        st.subheader(f"Skills Required for {recommended_career}")
        
        # Get required skills for the recommended career
        req_skills = sga.get_role_skills(recommended_career)
        
        if req_skills:
            # Create skill comparison
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Your Skills:**")
                for skill in all_skills[:10]:  # Show first 10
                    st.write(f"- {skill}")
                if len(all_skills) > 10:
                    st.write(f"... and {len(all_skills) - 10} more")
            
            with col2:
                st.write(f"**Required Skills for {recommended_career}:**")
                for skill in req_skills[:10]:  # Show first 10
                    status = "✅" if skill.lower() in [s.lower() for s in all_skills] else "❌"
                    st.write(f"{status} {skill}")
                if len(req_skills) > 10:
                    st.write(f"... and {len(req_skills) - 10} more")
        
        # Career readiness score
        if req_skills:
            readiness_score = sga.calculate_career_readiness_score(
                ', '.join(all_skills), 
                ', '.join(req_skills)
            )
            
            st.subheader("Career Readiness Score")
            st.markdown(f"### {readiness_score}/100")
            
            # Progress bar
            progress_html = f"""
            <div class="skill-bar">
                <div class="skill-bar-fill" style="width: {readiness_score}%;">{readiness_score}%</div>
            </div>
            """
            st.markdown(progress_html, unsafe_allow_html=True)

elif st.session_state.current_page == "Skill Gap Report":
    st.markdown('<h1 class="main-header">Skill Gap Analysis</h1>', unsafe_allow_html=True)
    
    if not st.session_state.career_recommendation:
        st.warning("Please get career recommendations first.")
        st.stop()
    
    recommended_career = st.session_state.career_recommendation['predicted_career']
    all_skills = []
    if st.session_state.student_data.get('current_skills'):
        all_skills.extend([s.strip() for s in st.session_state.student_data['current_skills'].split(',')])
    if st.session_state.resume_skills:
        all_skills.extend(st.session_state.resume_skills)
    
    all_skills = list(set(all_skills))
    
    with st.spinner("Analyzing skill gaps..."):
        try:
            # Perform skill gap analysis
            skill_gap_result = sga.analyze_student_vs_role(all_skills, recommended_career)
            st.session_state.skill_gap_report = sga.generate_skill_gap_report(skill_gap_result)
            
            report = st.session_state.skill_gap_report
            
            # Display summary
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Total Required Skills", report['summary']['total_required_skills'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Matched Skills", report['summary']['matched_skills'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Missing Skills", report['summary']['missing_skills'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Proficiency", f"{report['summary']['proficiency_percentage']}%")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Display matched skills
            st.subheader("✅ Matched Skills")
            if report['matched_skills']:
                matched_skills_list = [match[1] for match in report['matched_skills']]
                st.write(", ".join(matched_skills_list))
            else:
                st.write("No skills matched yet. Start learning to build your skills!")
            
            # Display missing skills
            st.subheader("❌ Missing Skills")
            if report['missing_skills']:
                missing_skills_list = report['missing_skills']
                st.write(", ".join(missing_skills_list))
                
                # Show missing skills as a bar chart
                missing_skills_df = pd.DataFrame({
                    'Skill': missing_skills_list,
                    'Priority': [1] * len(missing_skills_list)
                })
                
                fig = px.bar(missing_skills_df, x='Skill', y='Priority', 
                           title='Missing Skills Priority',
                           labels={'Priority': 'Priority Level'})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.write("Congratulations! You have all the required skills for this role.")
            
            # Display recommendations
            st.subheader("Recommendations")
            for rec in report['recommendations']:
                if rec['priority'] == 'urgent':
                    st.error(f"🚨 {rec['message']}")
                elif rec['priority'] == 'high':
                    st.warning(f"⚠️ {rec['message']}")
                elif rec['priority'] == 'medium':
                    st.info(f"ℹ️ {rec['message']}")
                else:
                    st.success(f"✅ {rec['message']}")
        
        except Exception as e:
            st.error(f"Error in skill gap analysis: {e}")

elif st.session_state.current_page == "Salary Prediction":
    st.markdown('<h1 class="main-header">Salary Prediction</h1>', unsafe_allow_html=True)
    
    if not st.session_state.career_recommendation:
        st.warning("Please get career recommendations first.")
        st.stop()
    
    recommended_career = st.session_state.career_recommendation['predicted_career']
    
    with st.spinner("Predicting salary..."):
        try:
            # Prepare student profile for salary prediction
            student_profile = st.session_state.student_data.copy()
            all_skills = []
            if st.session_state.student_data.get('current_skills'):
                all_skills.extend([s.strip() for s in st.session_state.student_data['current_skills'].split(',')])
            if st.session_state.resume_skills:
                all_skills.extend(st.session_state.resume_skills)
            all_skills = list(set(all_skills))
            
            student_profile['current_skills'] = ', '.join(all_skills)
            
            # Predict salary
            salary_pred = sp.predict_for_student_profile(
                student_profile,
                recommended_career,
                "Tech Company",  # Default company
                st.session_state.student_data.get('preferred_location', 'Not specified')
            )
            
            st.session_state.salary_prediction = salary_pred
            
            # Display prediction
            st.subheader(f"Expected Salary for {recommended_career}")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    label="Predicted Annual Salary (LPA)",
                    value=f"₹{salary_pred['predicted_salary']:.2f}",
                    delta=f"₹{salary_pred['predicted_range'][1] - salary_pred['predicted_range'][0]:.2f} range"
                )
            
            with col2:
                st.metric(
                    label="Confidence Level",
                    value=f"{salary_pred['confidence']:.1%}"
                )
            
            # Show salary range
            st.write(f"**Estimated Range:** ₹{salary_pred['predicted_range'][0]:.2f} - ₹{salary_pred['predicted_range'][1]:.2f} LPA")
            
            # Show salary insights
            st.subheader("Salary Insights")
            insights = sp.get_salary_insights(jobs_df)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Average Salary in Market:** ₹{insights['average_salary']:.2f} LPA")
                st.write(f"**Median Salary:** ₹{insights['median_salary']:.2f} LPA")
            
            with col2:
                st.write(f"**Minimum Salary:** ₹{insights['min_salary']:.2f} LPA")
                st.write(f"**Maximum Salary:** ₹{insights['max_salary']:.2f} LPA")
            
            # Show top paying locations
            st.subheader("Top Paying Locations")
            if 'top_paying_locations' in insights:
                top_locations_df = pd.DataFrame(
                    list(insights['top_paying_locations'].items()),
                    columns=['Location', 'Average Salary (LPA)']
                )
                st.bar_chart(top_locations_df.set_index('Location'))
        
        except Exception as e:
            st.error(f"Error predicting salary: {e}")

elif st.session_state.current_page == "Learning Roadmap":
    st.markdown('<h1 class="main-header">Learning Roadmap</h1>', unsafe_allow_html=True)
    
    if not st.session_state.skill_gap_report:
        st.warning("Please complete skill gap analysis first.")
        st.stop()
    
    missing_skills = st.session_state.skill_gap_report['missing_skills']
    if not missing_skills:
        st.info("No missing skills found. You're ready for your career!")
        st.stop()
    
    all_skills = []
    if st.session_state.student_data.get('current_skills'):
        all_skills.extend([s.strip() for s in st.session_state.student_data['current_skills'].split(',')])
    if st.session_state.resume_skills:
        all_skills.extend(st.session_state.resume_skills)
    all_skills = list(set(all_skills))
    
    with st.spinner("Generating learning roadmap..."):
        try:
            # Generate roadmap based on career goal and missing skills
            career_goal = st.session_state.career_recommendation['predicted_career'] if st.session_state.career_recommendation else "Software Engineer"
            
            roadmap = lrg.generate_career_specific_roadmap(
                career_goal,
                missing_skills,
                all_skills
            )
            
            st.session_state.learning_roadmap = roadmap
            
            # Display roadmap summary
            summary = lrg.get_roadmap_summary(roadmap)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Skills to Learn", summary['total_skills_to_learn'])
            
            with col2:
                st.metric("Duration", f"{summary['total_duration_months']} months")
            
            with col3:
                st.metric("Categories", len(summary['skill_categories_covered']))
            
            # Show monthly plans
            st.subheader("Monthly Learning Plan")
            
            for plan in roadmap['monthly_plans']:
                with st.expander(f"Month {plan['month']} - {plan['milestone']}"):
                    st.write(f"**Skills to Learn:** {', '.join(plan['skills_to_learn'])}")
                    st.write(f"**Estimated Duration:** {plan['estimated_duration']} weeks")
                    st.write(f"**Difficulty Level:** {plan['difficulty_level']}")
            
            # Show recommended order
            st.subheader("Recommended Learning Order")
            for i, skill in enumerate(roadmap['recommended_order'], 1):
                difficulty = lrg.get_skill_difficulty(skill)
                duration = lrg.get_skill_duration(skill)
                st.write(f"{i}. **{skill}** - {difficulty} (≈{duration} weeks)")
            
            # Show skill categories
            st.subheader("Skill Categories")
            for category, skills in roadmap['skill_categories'].items():
                with st.expander(category):
                    st.write(", ".join(skills))
        
        except Exception as e:
            st.error(f"Error generating roadmap: {e}")

elif st.session_state.current_page == "Admin Dashboard":
    st.markdown('<h1 class="main-header">Admin Dashboard</h1>', unsafe_allow_html=True)
    
    st.subheader("System Overview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Jobs", len(jobs_df))
    
    with col2:
        st.metric("Total Students", len(students_df))
    
    with col3:
        st.metric("Skill Categories", len(skills_mapping_df))
    
    # Job distribution by role
    st.subheader("Job Distribution by Role")
    role_counts = jobs_df['job_title'].value_counts()
    fig1 = px.pie(values=role_counts.values, names=role_counts.index, title="Job Roles Distribution")
    st.plotly_chart(fig1, use_container_width=True)
    
    # Skill demand analysis
    st.subheader("Top Demanded Skills")
    
    # Extract all skills from jobs
    all_job_skills = []
    for skills_str in jobs_df['required_skills']:
        if pd.notna(skills_str):
            all_job_skills.extend([skill.strip().lower() for skill in str(skills_str).split(',')])
    
    skill_counts = pd.Series(all_job_skills).value_counts().head(15)
    
    fig2 = px.bar(
        x=skill_counts.values, 
        y=skill_counts.index,
        orientation='h',
        title="Most Demanded Skills in Job Market",
        labels={'x': 'Number of Jobs', 'y': 'Skill'}
    )
    st.plotly_chart(fig2, use_container_width=True)
    
    # Experience level distribution
    st.subheader("Experience Level Distribution")
    if 'experience_level' in jobs_df.columns:
        exp_counts = jobs_df['experience_level'].value_counts()
        fig3 = px.bar(x=exp_counts.index, y=exp_counts.values, 
                     title="Experience Level Requirements",
                     labels={'x': 'Experience Level', 'y': 'Number of Jobs'})
        st.plotly_chart(fig3, use_container_width=True)
    
    # Salary distribution
    st.subheader("Salary Distribution")
    # Extract numeric salaries
    def extract_salary_numeric(salary_str):
        if pd.isna(salary_str):
            return 0
        import re
        range_match = re.match(r'(\d+)-(\d+)', str(salary_str))
        if range_match:
            min_val = int(range_match.group(1))
            max_val = int(range_match.group(2))
            return (min_val + max_val) / 2
        try:
            return float(salary_str)
        except ValueError:
            return 0
    
    numeric_salaries = jobs_df['salary_range'].apply(extract_salary_numeric)
    fig4 = px.histogram(x=numeric_salaries, nbins=20, 
                       title="Salary Distribution",
                       labels={'x': 'Salary (LPA)', 'y': 'Number of Jobs'})
    st.plotly_chart(fig4, use_container_width=True)
    
    # Data upload section
    st.subheader("Upload New Job Data")
    uploaded_csv = st.file_uploader("Upload jobs CSV file", type="csv")
    
    if uploaded_csv is not None:
        try:
            new_jobs_df = pd.read_csv(uploaded_csv)
            st.success("Data uploaded successfully!")
            st.write("Preview of uploaded data:")
            st.dataframe(new_jobs_df.head())
        except Exception as e:
            st.error(f"Error uploading data: {e}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>AI-Powered Smart Career & Skill Recommendation System</p>
    <p>© 2025 CareerAI. All rights reserved.</p>
</div>
""", unsafe_allow_html=True)