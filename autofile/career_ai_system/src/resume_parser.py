import PyPDF2
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    spacy = None
    SPACY_AVAILABLE = False
except Exception:
    spacy = None
    SPACY_AVAILABLE = False
import pandas as pd

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class ResumeParser:
    def __init__(self):
        # Load spaCy model for NER if available
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("Please install en_core_web_sm model using: python -m spacy download en_core_web_sm")
                self.nlp = None
        else:
            print("spaCy is not available. Resume parsing will work but without NER capabilities.")
            self.nlp = None
        
        # Define common technical skills
        self.technical_skills = {
            # Programming Languages
            'python', 'java', 'javascript', 'c++', 'c#', 'c', 'php', 'ruby', 'go', 'rust',
            'swift', 'kotlin', 'scala', 'r', 'matlab', 'perl', 'sql', 'typescript',
            
            # Web Technologies
            'html', 'css', 'react', 'angular', 'vue', 'node.js', 'express', 'django',
            'flask', 'laravel', 'spring', 'bootstrap', 'jquery', 'ajax', 'rest',
            
            # Databases
            'mysql', 'postgresql', 'mongodb', 'oracle', 'sqlserver', 'redis', 'cassandra',
            'sqlite', 'elasticsearch',
            
            # Cloud & DevOps
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git', 'github',
            'gitlab', 'bitbucket', 'terraform', 'ansible', 'puppet', 'vagrant',
            
            # Data Science & ML
            'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'scikit-learn',
            'pandas', 'numpy', 'matplotlib', 'seaborn', 'jupyter', 'tableau', 'powerbi',
            'hadoop', 'spark', 'kafka', 'r', 'statistics', 'nlp', 'computer vision',
            
            # Other Technologies
            'linux', 'unix', 'windows', 'macos', 'bash', 'powershell', 'agile', 'scrum',
            'ci/cd', 'testing', 'selenium', 'junit', 'pytest', 'api', 'rest api',
            'graphql', 'microservices', 'blockchain', 'cybersecurity', 'iot'
        }
        
        # Common soft skills
        self.soft_skills = {
            'communication', 'leadership', 'teamwork', 'problem solving', 'critical thinking',
            'creativity', 'adaptability', 'time management', 'organization', 'attention to detail',
            'analytical', 'interpersonal', 'negotiation', 'conflict resolution', 'empathy',
            'collaboration', 'decision making', 'project management', 'presentation',
            'research', 'multitasking'
        }
        
        # Common degree patterns
        self.degree_patterns = [
            r'bachelor.?s.*(?:in|of).*(computer science|software engineering|data science|information technology|mathematics|statistics|electrical engineering|mechanical engineering)',
            r'master.?s.*(?:in|of).*(computer science|software engineering|data science|information technology|mathematics|statistics|electrical engineering|mechanical engineering)',
            r'ph\.?d\.?(?:in|of).*(computer science|software engineering|data science|mathematics|statistics)',
            r'bs(?:in|in|,|:).*(computer science|software engineering|data science|information technology)',
            r'ms(?:in|in|,|:).*(computer science|software engineering|data science|information technology)'
        ]
        
        # Common experience patterns
        self.experience_patterns = [
            r'(\d+)\s*years?\s*experience',
            r'(\d+)\s*year\s*experience',
            r'experience.*?(\d+)\s*years?',
            r'(\d+)\+.*?experience'
        ]
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF file"""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text()
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
        
        return text
    
    def extract_skills(self, text):
        """Extract skills from text using keyword matching and NER"""
        text_lower = text.lower()
        found_skills = set()
        
        # Check for technical skills
        for skill in self.technical_skills:
            if skill in text_lower:
                found_skills.add(skill.title())
        
        # Check for soft skills
        for skill in self.soft_skills:
            if skill in text_lower:
                found_skills.add(skill.title())
        
        # Use spaCy for named entity recognition (if available)
        if self.nlp and SPACY_AVAILABLE:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ['ORG', 'PRODUCT', 'WORK_OF_ART', 'LAW', 'LANGUAGE']:
                    # Check if entity might be a technology/skill
                    ent_text = ent.text.lower()
                    if ent_text in self.technical_skills:
                        found_skills.add(ent.text.title())
        
        # Additional regex patterns for skills
        skill_patterns = [
            r'\b(react|angular|vue|node\.?js|express|django|flask|spring boot|laravel)\b',
            r'\b(aws|azure|gcp|docker|kubernetes|jenkins|terraform)\b',
            r'\b(tensorflow|pytorch|scikit-learn|pandas|numpy|matplotlib|seaborn)\b',
            r'\b(hadoop|spark|kafka|mongodb|postgresql|mysql|oracle)\b'
        ]
        
        for pattern in skill_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                found_skills.add(match.title())
        
        return list(found_skills)
    
    def extract_education(self, text):
        """Extract education information from text"""
        education_info = []
        text_lower = text.lower()
        
        for pattern in self.degree_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                education_info.append(match.title())
        
        # Look for education sections
        education_sections = re.split(r'\n\s*\n', text)
        for section in education_sections:
            if any(keyword in section.lower() for keyword in ['education', 'academic', 'degree', 'university', 'college']):
                # Extract degree information
                degree_matches = re.findall(r'([a-zA-Z\s]+(?:in|of|from|at)[a-zA-Z\s]+)', section)
                for match in degree_matches:
                    if any(deg_type in match.lower() for deg_type in ['bachelor', 'master', 'phd', 'bs', 'ms', 'ba', 'ma']):
                        education_info.append(match.strip())
        
        return list(set(education_info))
    
    def extract_experience_years(self, text):
        """Extract years of experience from text"""
        text_lower = text.lower()
        
        for pattern in self.experience_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                # Return the first match (highest experience mentioned)
                return max([int(match) for match in matches if match.isdigit()])
        
        return 0
    
    def extract_contact_info(self, text):
        """Extract contact information from text"""
        contact_info = {}
        
        # Email pattern
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        if emails:
            contact_info['email'] = emails[0]
        
        # Phone number pattern
        phone_pattern = r'(\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        phones = re.findall(phone_pattern, text)
        if phones:
            contact_info['phone'] = phones[0]
        
        # Location pattern (simple)
        location_patterns = [
            r'location[:\s]+([a-zA-Z\s,]+)',
            r'address[:\s]+([a-zA-Z\s,]+)',
            r'based\s+in\s+([a-zA-Z\s,]+)'
        ]
        
        for pattern in location_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                contact_info['location'] = matches[0].strip()
                break
        
        return contact_info
    
    def parse_resume(self, pdf_path):
        """Complete resume parsing function"""
        # Extract text from PDF
        text = self.extract_text_from_pdf(pdf_path)
        
        if not text:
            return {
                'skills': [],
                'education': [],
                'experience_years': 0,
                'contact_info': {},
                'text': ''
            }
        
        # Extract various components
        skills = self.extract_skills(text)
        education = self.extract_education(text)
        experience_years = self.extract_experience_years(text)
        contact_info = self.extract_contact_info(text)
        
        return {
            'skills': skills,
            'education': education,
            'experience_years': experience_years,
            'contact_info': contact_info,
            'text': text
        }
    
    def format_skills_for_model(self, skills_list):
        """Format extracted skills for model consumption"""
        if not skills_list:
            return ""
        return ", ".join([skill.lower() for skill in skills_list])