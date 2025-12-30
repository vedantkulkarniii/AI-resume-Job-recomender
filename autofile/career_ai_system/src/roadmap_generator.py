import pandas as pd
from datetime import datetime, timedelta
import json
from collections import defaultdict

class LearningRoadmapGenerator:
    def __init__(self):
        # Define skill categories and learning paths
        self.skill_categories = {
            'Programming Languages': {
                'Python': {'duration_weeks': 8, 'prerequisites': [], 'difficulty': 'Beginner'},
                'Java': {'duration_weeks': 10, 'prerequisites': [], 'difficulty': 'Beginner'},
                'JavaScript': {'duration_weeks': 6, 'prerequisites': [], 'difficulty': 'Beginner'},
                'C++': {'duration_weeks': 12, 'prerequisites': ['Basic Programming'], 'difficulty': 'Intermediate'},
                'C#': {'duration_weeks': 10, 'prerequisites': ['Basic Programming'], 'difficulty': 'Intermediate'},
                'Go': {'duration_weeks': 6, 'prerequisites': ['Basic Programming'], 'difficulty': 'Intermediate'},
                'Rust': {'duration_weeks': 12, 'prerequisites': ['C++'], 'difficulty': 'Advanced'},
                'TypeScript': {'duration_weeks': 4, 'prerequisites': ['JavaScript'], 'difficulty': 'Intermediate'}
            },
            'Web Development': {
                'HTML': {'duration_weeks': 2, 'prerequisites': [], 'difficulty': 'Beginner'},
                'CSS': {'duration_weeks': 3, 'prerequisites': ['HTML'], 'difficulty': 'Beginner'},
                'React': {'duration_weeks': 6, 'prerequisites': ['JavaScript'], 'difficulty': 'Intermediate'},
                'Angular': {'duration_weeks': 8, 'prerequisites': ['JavaScript'], 'difficulty': 'Intermediate'},
                'Vue': {'duration_weeks': 5, 'prerequisites': ['JavaScript'], 'difficulty': 'Intermediate'},
                'Node.js': {'duration_weeks': 6, 'prerequisites': ['JavaScript'], 'difficulty': 'Intermediate'},
                'Express': {'duration_weeks': 3, 'prerequisites': ['Node.js'], 'difficulty': 'Intermediate'},
                'Django': {'duration_weeks': 7, 'prerequisites': ['Python'], 'difficulty': 'Intermediate'},
                'Flask': {'duration_weeks': 5, 'prerequisites': ['Python'], 'difficulty': 'Intermediate'}
            },
            'Data Science & ML': {
                'Python': {'duration_weeks': 8, 'prerequisites': [], 'difficulty': 'Beginner'},
                'R': {'duration_weeks': 8, 'prerequisites': [], 'difficulty': 'Beginner'},
                'SQL': {'duration_weeks': 4, 'prerequisites': [], 'difficulty': 'Beginner'},
                'Pandas': {'duration_weeks': 4, 'prerequisites': ['Python'], 'difficulty': 'Intermediate'},
                'NumPy': {'duration_weeks': 3, 'prerequisites': ['Python'], 'difficulty': 'Intermediate'},
                'Matplotlib': {'duration_weeks': 2, 'prerequisites': ['Python'], 'difficulty': 'Intermediate'},
                'Scikit-learn': {'duration_weeks': 6, 'prerequisites': ['Python', 'Pandas'], 'difficulty': 'Intermediate'},
                'TensorFlow': {'duration_weeks': 8, 'prerequisites': ['Python', 'Scikit-learn'], 'difficulty': 'Advanced'},
                'PyTorch': {'duration_weeks': 8, 'prerequisites': ['Python', 'Scikit-learn'], 'difficulty': 'Advanced'},
                'Statistics': {'duration_weeks': 6, 'prerequisites': [], 'difficulty': 'Intermediate'},
                'Machine Learning': {'duration_weeks': 10, 'prerequisites': ['Python', 'Statistics'], 'difficulty': 'Advanced'},
                'Deep Learning': {'duration_weeks': 12, 'prerequisites': ['Machine Learning'], 'difficulty': 'Advanced'},
                'NLP': {'duration_weeks': 8, 'prerequisites': ['Machine Learning'], 'difficulty': 'Advanced'},
                'Computer Vision': {'duration_weeks': 10, 'prerequisites': ['Machine Learning'], 'difficulty': 'Advanced'}
            },
            'Cloud & DevOps': {
                'AWS': {'duration_weeks': 10, 'prerequisites': [], 'difficulty': 'Intermediate'},
                'Azure': {'duration_weeks': 10, 'prerequisites': [], 'difficulty': 'Intermediate'},
                'GCP': {'duration_weeks': 10, 'prerequisites': [], 'difficulty': 'Intermediate'},
                'Docker': {'duration_weeks': 4, 'prerequisites': [], 'difficulty': 'Intermediate'},
                'Kubernetes': {'duration_weeks': 8, 'prerequisites': ['Docker'], 'difficulty': 'Advanced'},
                'Terraform': {'duration_weeks': 6, 'prerequisites': [], 'difficulty': 'Intermediate'},
                'Jenkins': {'duration_weeks': 4, 'prerequisites': [], 'difficulty': 'Intermediate'},
                'Git': {'duration_weeks': 2, 'prerequisites': [], 'difficulty': 'Beginner'}
            },
            'Databases': {
                'SQL': {'duration_weeks': 4, 'prerequisites': [], 'difficulty': 'Beginner'},
                'MySQL': {'duration_weeks': 3, 'prerequisites': ['SQL'], 'difficulty': 'Beginner'},
                'PostgreSQL': {'duration_weeks': 3, 'prerequisites': ['SQL'], 'difficulty': 'Beginner'},
                'MongoDB': {'duration_weeks': 4, 'prerequisites': ['SQL'], 'difficulty': 'Intermediate'},
                'Redis': {'duration_weeks': 3, 'prerequisites': ['SQL'], 'difficulty': 'Intermediate'}
            }
        }
        
        # Career-specific roadmaps
        self.career_roadmaps = {
            'Software Engineer': {
                'core_skills': ['Python', 'Java', 'JavaScript', 'SQL', 'Git'],
                'web_dev': ['HTML', 'CSS', 'React', 'Node.js'],
                'duration_months': 6
            },
            'Data Scientist': {
                'core_skills': ['Python', 'R', 'SQL', 'Statistics', 'Pandas'],
                'ml_skills': ['Scikit-learn', 'Machine Learning', 'Deep Learning'],
                'visualization': ['Matplotlib', 'Seaborn', 'Tableau'],
                'duration_months': 8
            },
            'Frontend Developer': {
                'core_skills': ['HTML', 'CSS', 'JavaScript'],
                'frameworks': ['React', 'Vue', 'Angular'],
                'tools': ['Webpack', 'SASS', 'Git'],
                'duration_months': 5
            },
            'Backend Engineer': {
                'core_skills': ['Python', 'Java', 'Node.js', 'SQL'],
                'frameworks': ['Django', 'Express', 'Spring'],
                'databases': ['PostgreSQL', 'MongoDB'],
                'duration_months': 6
            },
            'DevOps Engineer': {
                'core_skills': ['Linux', 'Git', 'CI/CD'],
                'cloud': ['AWS', 'Docker', 'Kubernetes'],
                'tools': ['Terraform', 'Jenkins', 'Ansible'],
                'duration_months': 7
            },
            'Machine Learning Engineer': {
                'core_skills': ['Python', 'Statistics', 'Mathematics'],
                'ml_frameworks': ['TensorFlow', 'PyTorch', 'Scikit-learn'],
                'specializations': ['Deep Learning', 'NLP', 'Computer Vision'],
                'duration_months': 10
            }
        }
    
    def get_skill_duration(self, skill):
        """Get the estimated duration to learn a skill"""
        for category, skills in self.skill_categories.items():
            if skill in skills:
                return skills[skill]['duration_weeks']
        return 4  # Default duration if not found
    
    def get_skill_difficulty(self, skill):
        """Get the difficulty level of a skill"""
        for category, skills in self.skill_categories.items():
            if skill in skills:
                return skills[skill]['difficulty']
        return 'Intermediate'  # Default difficulty
    
    def get_skill_prerequisites(self, skill):
        """Get prerequisites for a skill"""
        for category, skills in self.skill_categories.items():
            if skill in skills:
                return skills[skill]['prerequisites']
        return []
    
    def generate_personalized_roadmap(self, missing_skills, current_skills=None, career_goal=None):
        """Generate a personalized learning roadmap"""
        if current_skills is None:
            current_skills = []
        
        roadmap = {
            'start_date': datetime.now().strftime('%Y-%m-%d'),
            'total_duration_weeks': 0,
            'milestones': [],
            'monthly_plans': [],
            'recommended_order': [],
            'skill_categories': defaultdict(list)
        }
        
        # Calculate total duration
        total_duration = sum([self.get_skill_duration(skill) for skill in missing_skills])
        roadmap['total_duration_weeks'] = total_duration
        
        # Generate monthly plans
        months_needed = max(1, (total_duration // 4) + (1 if total_duration % 4 > 0 else 0))
        
        # Create a dependency-aware learning order
        ordered_skills = self._create_learning_order(missing_skills, current_skills)
        roadmap['recommended_order'] = ordered_skills
        
        # Group skills by category
        for skill in ordered_skills:
            for category, skills in self.skill_categories.items():
                if skill in skills:
                    roadmap['skill_categories'][category].append(skill)
                    break
        
        # Create monthly plans
        skills_per_month = max(1, len(ordered_skills) // months_needed)
        
        for month in range(1, months_needed + 1):
            start_idx = (month - 1) * skills_per_month
            end_idx = min(month * skills_per_month, len(ordered_skills))
            month_skills = ordered_skills[start_idx:end_idx]
            
            month_plan = {
                'month': month,
                'skills_to_learn': month_skills,
                'estimated_duration': sum([self.get_skill_duration(skill) for skill in month_skills]),
                'difficulty_level': self._calculate_month_difficulty(month_skills),
                'milestone': f'Month {month} Completion'
            }
            
            roadmap['monthly_plans'].append(month_plan)
        
        # Create milestones
        milestone_interval = max(1, months_needed // 3)
        for i in range(milestone_interval, months_needed + 1, milestone_interval):
            roadmap['milestones'].append({
                'month': i,
                'description': f'Complete {i} months of learning',
                'skills_completed': sum([len(plan['skills_to_learn']) for plan in roadmap['monthly_plans'][:i]])
            })
        
        # Add final milestone
        roadmap['milestones'].append({
            'month': months_needed,
            'description': 'Complete all missing skills',
            'skills_completed': len(ordered_skills)
        })
        
        return roadmap
    
    def _create_learning_order(self, missing_skills, current_skills):
        """Create an order for learning skills based on prerequisites"""
        ordered_skills = []
        available_skills = set(current_skills)
        remaining_skills = set(missing_skills)
        
        # Keep iterating until we can't add any more skills
        while remaining_skills:
            added_this_iteration = False
            
            for skill in list(remaining_skills):
                prerequisites = self.get_skill_prerequisites(skill)
                
                # Check if all prerequisites are met (either from current skills or already added)
                if all(pre in available_skills for pre in prerequisites):
                    ordered_skills.append(skill)
                    available_skills.add(skill)
                    remaining_skills.remove(skill)
                    added_this_iteration = True
            
            # If no skills were added in this iteration, we have a circular dependency or missing prerequisites
            if not added_this_iteration:
                # Add any remaining skills that don't have unmet prerequisites
                for skill in list(remaining_skills):
                    prerequisites = self.get_skill_prerequisites(skill)
                    unmet_prereqs = [pre for pre in prerequisites if pre not in available_skills]
                    
                    # If unmet prerequisites are also in remaining skills, we have a circular dependency
                    if any(pre in remaining_skills for pre in unmet_prereqs):
                        # For now, just add the skill and warn the user
                        ordered_skills.append(skill)
                        available_skills.add(skill)
                        remaining_skills.remove(skill)
                    else:
                        # There are unmet prerequisites that aren't in remaining skills
                        # This means the user should learn these prerequisites first
                        # For now, we'll just add the skill anyway
                        ordered_skills.append(skill)
                        available_skills.add(skill)
                        remaining_skills.remove(skill)
        
        return ordered_skills
    
    def _calculate_month_difficulty(self, skills):
        """Calculate the overall difficulty for a month"""
        difficulties = [self.get_skill_difficulty(skill) for skill in skills]
        
        # Count difficulty levels
        difficulty_counts = {'Beginner': 0, 'Intermediate': 0, 'Advanced': 0}
        for diff in difficulties:
            if diff in difficulty_counts:
                difficulty_counts[diff] += 1
        
        # Determine overall difficulty
        if difficulty_counts['Advanced'] > len(skills) // 2:
            return 'Advanced'
        elif difficulty_counts['Intermediate'] > len(skills) // 2:
            return 'Intermediate'
        else:
            return 'Beginner'
    
    def generate_career_specific_roadmap(self, career_goal, missing_skills, current_skills=None):
        """Generate a career-specific learning roadmap"""
        if current_skills is None:
            current_skills = []
        
        if career_goal not in self.career_roadmaps:
            # If career goal not found, use generic approach
            return self.generate_personalized_roadmap(missing_skills, current_skills)
        
        career_info = self.career_roadmaps[career_goal]
        duration_months = career_info['duration_months']
        
        # Filter missing skills to only those relevant to the career
        career_skills = []
        for category_skills in career_info.values():
            if isinstance(category_skills, list):
                career_skills.extend(category_skills)
        
        relevant_missing_skills = [skill for skill in missing_skills if skill in career_skills]
        
        # Generate the roadmap
        roadmap = self.generate_personalized_roadmap(relevant_missing_skills, current_skills, career_goal)
        
        # Add career-specific information
        roadmap['career_goal'] = career_goal
        roadmap['career_requirements'] = career_info
        roadmap['relevance_score'] = len(relevant_missing_skills) / len(missing_skills) if missing_skills else 0
        
        return roadmap
    
    def generate_skill_recommendations(self, skill_gap_report):
        """Generate recommendations based on skill gap report"""
        recommendations = {
            'priority_skills': [],
            'learning_path': [],
            'resources': [],
            'timeline': {}
        }
        
        missing_skills = skill_gap_report.get('missing_skills', [])
        if not missing_skills:
            return recommendations
        
        # Sort skills by importance (for now, just by category)
        priority_skills = []
        for category, skills in skill_gap_report.get('skill_categories', {}).items():
            for skill in skills:
                if skill in missing_skills:
                    priority_skills.append({
                        'skill': skill,
                        'category': category,
                        'duration_weeks': self.get_skill_duration(skill),
                        'difficulty': self.get_skill_difficulty(skill)
                    })
        
        recommendations['priority_skills'] = sorted(
            priority_skills, 
            key=lambda x: x['duration_weeks']
        )
        
        # Generate learning path
        roadmap = self.generate_personalized_roadmap(missing_skills)
        recommendations['learning_path'] = roadmap
        
        # Add resource recommendations
        for skill in missing_skills:
            resources = self._get_learning_resources(skill)
            recommendations['resources'].extend(resources)
        
        # Timeline
        recommendations['timeline'] = {
            'total_weeks': roadmap['total_duration_weeks'],
            'total_months': max(1, roadmap['total_duration_weeks'] // 4),
            'start_date': roadmap['start_date']
        }
        
        return recommendations
    
    def _get_learning_resources(self, skill):
        """Get recommended learning resources for a skill"""
        resources = []
        
        # Common platforms
        platforms = {
            'Coursera': f'https://www.coursera.org/courses?query={skill}',
            'Udemy': f'https://www.udemy.com/courses/search/?q={skill}',
            'edX': f'https://www.edx.org/learn/{skill.replace(" ", "-").lower()}',
            'Kaggle': f'https://www.kaggle.com/learn/{skill.replace(" ", "-").lower()}',
            'Documentation': self._get_documentation_link(skill)
        }
        
        for platform, link in platforms.items():
            if link:  # Only add if link is not empty
                resources.append({
                    'platform': platform,
                    'link': link,
                    'type': 'Course' if platform != 'Documentation' else 'Documentation'
                })
        
        return resources
    
    def _get_documentation_link(self, skill):
        """Get official documentation link for a skill"""
        skill_lower = skill.lower()
        
        docs = {
            'python': 'https://docs.python.org/',
            'java': 'https://docs.oracle.com/en/java/',
            'javascript': 'https://developer.mozilla.org/en-US/docs/Web/JavaScript',
            'react': 'https://react.dev/',
            'angular': 'https://angular.io/',
            'vue': 'https://vuejs.org/',
            'node.js': 'https://nodejs.org/en/docs/',
            'sql': 'https://www.w3schools.com/sql/',
            'git': 'https://git-scm.com/doc',
            'docker': 'https://docs.docker.com/',
            'kubernetes': 'https://kubernetes.io/docs/',
            'aws': 'https://docs.aws.amazon.com/',
            'azure': 'https://docs.microsoft.com/en-us/azure/',
            'tensorflow': 'https://www.tensorflow.org/api_docs',
            'pytorch': 'https://pytorch.org/docs/stable/index.html',
            'pandas': 'https://pandas.pydata.org/docs/',
            'scikit-learn': 'https://scikit-learn.org/stable/',
            'html': 'https://developer.mozilla.org/en-US/docs/Web/HTML',
            'css': 'https://developer.mozilla.org/en-US/docs/Web/CSS'
        }
        
        # Check for exact match
        if skill_lower in docs:
            return docs[skill_lower]
        
        # Check for partial matches
        for key, value in docs.items():
            if skill_lower in key or key in skill_lower:
                return value
        
        return ''
    
    def export_roadmap(self, roadmap, filename):
        """Export roadmap to JSON file"""
        with open(filename, 'w') as f:
            json.dump(roadmap, f, indent=2)
    
    def get_roadmap_summary(self, roadmap):
        """Get a summary of the learning roadmap"""
        return {
            'total_skills_to_learn': len(roadmap['recommended_order']),
            'total_duration_weeks': roadmap['total_duration_weeks'],
            'total_duration_months': max(1, roadmap['total_duration_weeks'] // 4),
            'skill_categories_covered': list(roadmap['skill_categories'].keys()),
            'monthly_plans_count': len(roadmap['monthly_plans']),
            'milestones_count': len(roadmap['milestones'])
        }