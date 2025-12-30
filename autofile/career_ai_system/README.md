# AI-Powered Smart Career & Skill Recommendation System

A comprehensive AI-powered system that helps students and professionals discover their ideal career paths based on their skills, experience, and interests. The system provides personalized career recommendations, skill gap analysis, salary predictions, and learning roadmaps.

## 🚀 Features

- **Career Recommendation**: Get personalized career suggestions using machine learning
- **Skill Gap Analysis**: Identify missing skills for your dream job
- **Salary Prediction**: Estimate potential earnings based on skills and experience
- **Learning Roadmaps**: Receive personalized learning paths with monthly plans
- **Resume Parsing**: Automatically extract skills from your resume (PDF format)
- **Student Clustering**: Group students with similar skill sets
- **Admin Dashboard**: Manage job data and view skill demand analytics

## 📊 Data Sources

The system uses three main datasets:
- `jobs.csv`: Contains job listings with required skills, experience levels, and salary ranges
- `students.csv`: Contains student profiles with current skills and backgrounds
- `skills_mapping.csv`: Maps career roles to required skills

## 🏗️ Project Structure

```
career_ai_system/
│
├── data/
│   ├── jobs.csv               # Job listings with requirements
│   ├── students.csv           # Student profiles
│   ├── skills_mapping.csv     # Role to skills mapping
│
├── models/
│   ├── career_model.pkl       # Trained career recommendation model
│   ├── salary_model.pkl       # Trained salary prediction model
│   ├── clustering_model.pkl   # Trained clustering model
│
├── src/
│   ├── data_preprocessing.py  # Data cleaning and preprocessing
│   ├── resume_parser.py       # PDF resume parsing and skill extraction
│   ├── skill_gap.py           # Skill gap analysis
│   ├── career_recommender.py  # Career recommendation engine
│   ├── salary_prediction.py   # Salary prediction model
│   ├── clustering.py          # Student clustering
│   ├── roadmap_generator.py   # Learning roadmap generation
│
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## 🛠️ Installation

1. Clone the repository or download the project files
2. Create a virtual environment (recommended):
   ```bash
   python -m venv career_ai_env
   ```
3. Activate the virtual environment:
   - On Windows:
     ```bash
     career_ai_env\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source career_ai_env/bin/activate
     ```
4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Install the spaCy English model:
   ```bash
   python -m spacy download en_core_web_sm
   ```

## 🚀 Usage

Run the application using Streamlit:
```bash
streamlit run app.py
```

The application will open in your default browser. Navigate through the different sections:

1. **Home**: Overview of the system
2. **Student Profile**: Enter your personal information and skills
3. **Resume Upload**: Upload a PDF resume for automatic skill extraction
4. **Career Recommendation**: Get personalized career suggestions
5. **Skill Gap Report**: Analyze the gap between your skills and target role
6. **Salary Prediction**: Estimate potential earnings
7. **Learning Roadmap**: Get a personalized learning plan
8. **Admin Dashboard**: Manage data and view analytics

## 📈 Advanced Features

### Career Readiness Score
The system calculates a career readiness score (0-100) based on how many required skills you currently possess for your target role.

### Skill Strength Visualization
Visual charts showing your proficiency in different skill categories compared to job requirements.

### Industry vs Student Comparison
Compare your skill set with industry demands and other students.

### Downloadable Career Reports
Generate and download comprehensive career reports with recommendations.

## 🧠 Machine Learning Models

### Career Recommendation Model
- Uses Random Forest classifier to match students with suitable career paths
- Considers skills, experience, education, and other factors
- Provides confidence scores for recommendations

### Salary Prediction Model
- Uses Random Forest regressor to predict salary ranges
- Factors in experience level, location, skills, and education
- Provides prediction intervals for better accuracy

### Student Clustering Model
- Uses K-Means clustering to group students with similar skill sets
- Helps identify peer groups and learning communities
- Supports collaborative learning recommendations

## 📊 Analytics & Insights

The admin dashboard provides valuable insights including:
- Job distribution by role
- Top demanded skills in the market
- Experience level requirements
- Salary distribution analysis
- Skill demand trends

## 🤖 Technologies Used

- **Python**: Core programming language
- **Streamlit**: Web application framework
- **Pandas/Numpy**: Data manipulation and analysis
- **Scikit-learn**: Machine learning algorithms
- **SpaCy**: Natural language processing for resume parsing
- **NLTK**: Additional NLP tools
- **Plotly/Seaborn**: Data visualization
- **PyPDF2**: PDF processing

## 🎯 Use Cases

- **Students**: Discover suitable career paths and skill development plans
- **Professionals**: Identify skill gaps for career transitions
- **Educational Institutions**: Understand market demands and curriculum planning
- **Career Counselors**: Provide data-driven guidance to clients

## 📚 Future Enhancements

- Integration with job portals for real-time opportunities
- Advanced NLP for better resume parsing
- Mobile application development
- API endpoints for third-party integrations
- Enhanced clustering with deep learning models
- Personalized mentor matching

## 📄 License

This project is created for educational and demonstration purposes. Feel free to use and modify for your own projects.

## 🤝 Contributing

Contributions are welcome! Feel free to submit pull requests or open issues for improvements and bug fixes.

---

Made with ❤️ using Python and Streamlit