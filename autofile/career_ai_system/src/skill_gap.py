import pandas as pd
from collections import Counter
import difflib

class SkillGapAnalyzer:
    def __init__(self):
        self.skills_mapping = None
    
    def load_skills_mapping(self, csv_path):
        """Load the skills mapping from CSV"""
        self.skills_mapping = pd.read_csv(csv_path)
        return self.skills_mapping
    
    def calculate_skill_similarity(self, skill1, skill2):
        """Calculate similarity between two skills using string similarity"""
        return difflib.SequenceMatcher(None, skill1.lower(), skill2.lower()).ratio()
    
    def normalize_skill_name(self, skill):
        """Normalize skill name for comparison"""
        # Remove common variations and standardize
        skill = skill.lower().strip()
        # Common abbreviations and variations
        skill = skill.replace('js', 'javascript')
        skill = skill.replace('ml', 'machine learning')
        skill = skill.replace('ai', 'artificial intelligence')
        skill = skill.replace('c++', 'cpp')
        skill = skill.replace('c#', 'csharp')
        skill = skill.replace('aws', 'amazon web services')
        skill = skill.replace('azure', 'microsoft azure')
        return skill
    
    def extract_skills_from_string(self, skills_string):
        """Extract skills from a comma-separated string"""
        if pd.isna(skills_string) or skills_string == '':
            return []
        
        skills = [skill.strip() for skill in str(skills_string).split(',')]
        return [skill for skill in skills if skill]
    
    def find_matching_skills(self, student_skills, job_skills, threshold=0.8):
        """Find matching skills between student and job requirements"""
        matches = []
        unmatched_student = []
        unmatched_job = job_skills.copy()
        
        for student_skill in student_skills:
            student_normalized = self.normalize_skill_name(student_skill)
            matched = False
            
            for i, job_skill in enumerate(job_skills):
                job_normalized = self.normalize_skill_name(job_skill)
                
                if self.calculate_skill_similarity(student_normalized, job_normalized) >= threshold:
                    matches.append((student_skill, job_skill))
                    if job_skill in unmatched_job:
                        unmatched_job.remove(job_skill)
                    matched = True
                    break
            
            if not matched:
                unmatched_student.append(student_skill)
        
        return matches, unmatched_student, unmatched_job
    
    def analyze_skill_gap(self, student_skills, job_skills):
        """Analyze skill gap between student and job requirements"""
        if isinstance(student_skills, str):
            student_skills = self.extract_skills_from_string(student_skills)
        
        if isinstance(job_skills, str):
            job_skills = self.extract_skills_from_string(job_skills)
        
        matches, unmatched_student, unmatched_job = self.find_matching_skills(
            student_skills, job_skills
        )
        
        # Calculate metrics
        total_required_skills = len(job_skills)
        matched_skills_count = len(matches)
        missing_skills_count = len(unmatched_job)
        extra_skills_count = len(unmatched_student)
        
        # Calculate proficiency percentage
        proficiency_percentage = (matched_skills_count / total_required_skills * 100) if total_required_skills > 0 else 0
        
        result = {
            'matches': matches,
            'missing_skills': unmatched_job,
            'extra_skills': unmatched_student,
            'total_required_skills': total_required_skills,
            'matched_skills_count': matched_skills_count,
            'missing_skills_count': missing_skills_count,
            'extra_skills_count': extra_skills_count,
            'proficiency_percentage': proficiency_percentage
        }
        
        return result
    
    def get_role_skills(self, role_name):
        """Get required skills for a specific role"""
        if self.skills_mapping is None:
            raise ValueError("Skills mapping not loaded. Call load_skills_mapping first.")
        
        role_row = self.skills_mapping[self.skills_mapping['role'].str.lower() == role_name.lower()]
        
        if role_row.empty:
            # Try fuzzy matching
            roles = self.skills_mapping['role'].tolist()
            closest_matches = difflib.get_close_matches(role_name.lower(), 
                                                      [r.lower() for r in roles], 
                                                      n=1, cutoff=0.6)
            if closest_matches:
                role_row = self.skills_mapping[
                    self.skills_mapping['role'].str.lower() == closest_matches[0].lower()
                ]
        
        if not role_row.empty:
            skills_str = role_row['skills'].iloc[0]
            return self.extract_skills_from_string(skills_str)
        else:
            return []
    
    def analyze_student_vs_role(self, student_skills, role_name):
        """Analyze skill gap between student and a specific role"""
        role_skills = self.get_role_skills(role_name)
        return self.analyze_skill_gap(student_skills, role_skills)
    
    def generate_skill_gap_report(self, analysis_result):
        """Generate a comprehensive skill gap report"""
        report = {
            'summary': {
                'total_required_skills': analysis_result['total_required_skills'],
                'matched_skills': analysis_result['matched_skills_count'],
                'missing_skills': analysis_result['missing_skills_count'],
                'extra_skills': analysis_result['extra_skills_count'],
                'proficiency_percentage': round(analysis_result['proficiency_percentage'], 2)
            },
            'matched_skills': analysis_result['matches'],
            'missing_skills': analysis_result['missing_skills'],
            'extra_skills': analysis_result['extra_skills'],
            'recommendations': self.generate_recommendations(analysis_result)
        }
        
        return report
    
    def generate_recommendations(self, analysis_result):
        """Generate recommendations based on skill gap analysis"""
        recommendations = []
        
        missing_count = analysis_result['missing_skills_count']
        matched_count = analysis_result['matched_skills_count']
        total_required = analysis_result['total_required_skills']
        
        if total_required > 0:
            proficiency = matched_count / total_required
        else:
            proficiency = 0
        
        # Career readiness score (0-100)
        career_readiness = min(100, int(proficiency * 100))
        
        if career_readiness >= 80:
            recommendations.append({
                'category': 'High Readiness',
                'message': f'Excellent! Your skill match is {career_readiness}%. You are well-prepared for this role.',
                'priority': 'low'
            })
        elif career_readiness >= 60:
            recommendations.append({
                'category': 'Moderate Readiness',
                'message': f'Good potential! Your skill match is {career_readiness}%. Focus on acquiring the missing skills.',
                'priority': 'medium'
            })
        elif career_readiness >= 40:
            recommendations.append({
                'category': 'Low Readiness',
                'message': f'Moderate skill gap. Your match is {career_readiness}%. Significant skill development needed.',
                'priority': 'high'
            })
        else:
            recommendations.append({
                'category': 'Significant Gap',
                'message': f'Large skill gap detected. Your match is {career_readiness}%. Major reskilling recommended.',
                'priority': 'urgent'
            })
        
        # Recommendations for missing skills
        if missing_count > 0:
            recommendations.append({
                'category': 'Skill Acquisition',
                'message': f'You need to acquire {missing_count} missing skills to be competitive for this role.',
                'priority': 'high'
            })
        
        # Recommendations for skill improvement
        if matched_count > 0:
            recommendations.append({
                'category': 'Skill Enhancement',
                'message': f'You have {matched_count} matching skills. Focus on deepening expertise in these areas.',
                'priority': 'medium'
            })
        
        return recommendations
    
    def compare_multiple_roles(self, student_skills, role_names):
        """Compare student skills against multiple roles"""
        comparisons = {}
        
        for role in role_names:
            role_skills = self.get_role_skills(role)
            analysis = self.analyze_skill_gap(student_skills, role_skills)
            comparisons[role] = {
                'proficiency_percentage': analysis['proficiency_percentage'],
                'missing_skills_count': analysis['missing_skills_count'],
                'matched_skills_count': analysis['matched_skills_count'],
                'analysis': analysis
            }
        
        # Sort by proficiency percentage
        sorted_comparisons = dict(sorted(
            comparisons.items(), 
            key=lambda x: x[1]['proficiency_percentage'], 
            reverse=True
        ))
        
        return sorted_comparisons