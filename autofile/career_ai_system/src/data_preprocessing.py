import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import re

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.skill_vectorizer = TfidfVectorizer(tokenizer=self._tokenize_skills, lowercase=True)
    
    def _tokenize_skills(self, text):
        """Custom tokenizer for skills that splits by comma and cleans whitespace"""
        if pd.isna(text):
            return []
        # Split by comma and clean up skills
        skills = [skill.strip().lower() for skill in text.split(',')]
        return [skill for skill in skills if skill]
    
    def load_and_clean_data(self, csv_path):
        """Load and clean data from CSV file"""
        df = pd.read_csv(csv_path)
        
        # Handle missing values
        df = df.fillna('')
        
        # Clean skill columns by removing extra spaces and standardizing format
        if 'required_skills' in df.columns:
            df['required_skills'] = df['required_skills'].apply(
                lambda x: ', '.join([skill.strip() for skill in str(x).split(',')]) if x else ''
            )
        
        if 'current_skills' in df.columns:
            df['current_skills'] = df['current_skills'].apply(
                lambda x: ', '.join([skill.strip() for skill in str(x).split(',')]) if x else ''
            )
        
        return df
    
    def encode_categorical_features(self, df, columns):
        """Encode categorical features using Label Encoding"""
        df_encoded = df.copy()
        
        for col in columns:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    # Handle unseen labels by assigning them to a default value
                    df_encoded[col] = df[col].apply(
                        lambda x: self.label_encoders[col].transform([str(x)])[0] 
                        if str(x) in self.label_encoders[col].classes_ 
                        else -1
                    )
        
        return df_encoded
    
    def normalize_skills(self, skills_series):
        """Normalize and standardize skills in a series"""
        normalized_skills = []
        
        for skills in skills_series:
            if pd.isna(skills) or skills == '':
                normalized_skills.append('')
                continue
                
            # Split skills by comma, clean, and rejoin
            skill_list = [skill.strip().lower() for skill in str(skills).split(',')]
            skill_list = [skill for skill in skill_list if skill]  # Remove empty strings
            normalized_skills.append(', '.join(skill_list))
        
        return pd.Series(normalized_skills)
    
    def create_skill_features(self, skills_series):
        """Convert skills into numerical features using TF-IDF"""
        # Convert skills to document format for TF-IDF
        skills_documents = skills_series.apply(lambda x: ' '.join(self._tokenize_skills(x))).tolist()
        
        # Fit and transform the skills
        skill_features = self.skill_vectorizer.fit_transform(skills_documents)
        
        return skill_features.toarray()
    
    def get_skill_feature_names(self):
        """Get feature names from the fitted skill vectorizer"""
        return self.skill_vectorizer.get_feature_names_out()
    
    def transform_skills_to_features(self, skills_series):
        """Transform new skills data using the fitted vectorizer"""
        skills_documents = skills_series.apply(lambda x: ' '.join(self._tokenize_skills(x))).tolist()
        skill_features = self.skill_vectorizer.transform(skills_documents)
        return skill_features.toarray()
    
    def scale_features(self, features):
        """Scale numerical features"""
        return self.scaler.fit_transform(features)
    
    def transform_features(self, features):
        """Transform features using fitted scaler"""
        return self.scaler.transform(features)
    
    def get_feature_importance_mapping(self, df, target_column):
        """Calculate feature importance for categorical features"""
        feature_importance = {}
        
        for col in df.columns:
            if col != target_column and df[col].dtype in ['object', 'category']:
                # Calculate unique value counts for categorical features
                feature_importance[col] = df[col].value_counts().to_dict()
        
        return feature_importance