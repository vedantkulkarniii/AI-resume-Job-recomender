import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import pickle
from collections import Counter

class CareerRecommender:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_columns = None
    
    def prepare_features(self, df):
        """Prepare features for training the model"""
        # Create skill-based features using one-hot encoding approach
        all_skills = set()
        
        # Collect all unique skills
        for skills_str in df['current_skills']:
            if pd.notna(skills_str):
                skills = [skill.strip().lower() for skill in str(skills_str).split(',')]
                all_skills.update(skills)
        
        # Create binary features for each skill
        skill_features = pd.DataFrame(index=df.index)
        
        for skill in all_skills:
            skill_features[f'has_skill_{skill}'] = df['current_skills'].apply(
                lambda x: 1 if pd.notna(x) and skill in str(x).lower() else 0
            )
        
        # Add other features
        feature_df = pd.DataFrame(index=df.index)
        
        # Encode categorical features
        categorical_features = ['major', 'experience_level']
        for col in categorical_features:
            if col in df.columns:
                le = LabelEncoder()
                feature_df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        
        # Add numerical features
        numerical_features = ['age']
        for col in numerical_features:
            if col in df.columns:
                feature_df[col] = df[col]
        
        # Combine all features
        final_features = pd.concat([skill_features, feature_df], axis=1)
        
        # Fill any remaining NaN values
        final_features = final_features.fillna(0)
        
        self.feature_columns = final_features.columns.tolist()
        
        return final_features
    
    def train_model(self, students_df, jobs_df):
        """Train the career recommendation model"""
        # Prepare features from students data
        X = self.prepare_features(students_df)
        
        # Prepare target variable (we'll use job titles as target)
        # For this example, we'll map students to the closest matching job based on skills
        y = self._create_target_labels(students_df, jobs_df)
        
        # Encode the target labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42
        )
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model accuracy: {accuracy:.2f}")
        
        # Store feature columns for prediction
        self.is_trained = True
        
        return accuracy
    
    def _create_target_labels(self, students_df, jobs_df):
        """Create target labels by matching students to most similar jobs"""
        labels = []
        
        for idx, student in students_df.iterrows():
            student_skills = set([s.strip().lower() for s in str(student['current_skills']).split(',')])
            
            best_match_score = -1
            best_job_title = 'Other'
            
            for job_idx, job in jobs_df.iterrows():
                job_skills = set([s.strip().lower() for s in str(job['required_skills']).split(',')])
                
                # Calculate overlap score
                overlap = len(student_skills.intersection(job_skills))
                total_skills = len(student_skills.union(job_skills))
                score = overlap / total_skills if total_skills > 0 else 0
                
                if score > best_match_score:
                    best_match_score = score
                    best_job_title = job['job_title']
            
            labels.append(best_job_title)
        
        return labels
    
    def predict_career(self, student_data):
        """Predict the best career for a student"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model first.")
        
        # Prepare features for the student
        student_df = pd.DataFrame([student_data])
        X = self.prepare_features(student_df)
        
        # Ensure X has the same columns as training data
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        
        X = X[self.feature_columns]
        
        # Make prediction
        prediction_encoded = self.model.predict(X)[0]
        prediction_proba = self.model.predict_proba(X)[0]
        
        # Decode the prediction
        predicted_career = self.label_encoder.inverse_transform([prediction_encoded])[0]
        
        # Get top predictions with probabilities
        top_indices = np.argsort(prediction_proba)[-3:][::-1]  # Top 3
        top_predictions = []
        
        for idx in top_indices:
            career = self.label_encoder.inverse_transform([idx])[0]
            prob = prediction_proba[idx]
            top_predictions.append((career, prob))
        
        return {
            'predicted_career': predicted_career,
            'top_predictions': top_predictions,
            'confidence': float(max(prediction_proba))
        }
    
    def get_feature_importance(self):
        """Get feature importance from the trained model"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model first.")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(10)  # Top 10 important features
    
    def save_model(self, filepath):
        """Save the trained model to a file"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model first.")
        
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'feature_columns': self.feature_columns,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath):
        """Load a trained model from a file"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.feature_columns = model_data['feature_columns']
        self.is_trained = model_data['is_trained']
    
    def recommend_skills_for_career(self, career_title, skills_mapping_df):
        """Recommend skills needed for a specific career"""
        # Find the job title in the skills mapping
        career_row = skills_mapping_df[
            skills_mapping_df['role'].str.lower() == career_title.lower()
        ]
        
        if career_row.empty:
            # Try partial matching
            for idx, row in skills_mapping_df.iterrows():
                if career_title.lower() in row['role'].lower() or row['role'].lower() in career_title.lower():
                    career_row = skills_mapping_df.iloc[[idx]]
                    break
        
        if not career_row.empty:
            required_skills = career_row['skills'].iloc[0]
            return [skill.strip() for skill in required_skills.split(',')]
        else:
            return []
    
    def calculate_career_readiness_score(self, student_skills, required_skills):
        """Calculate career readiness score (0-100)"""
        student_skill_set = set([s.lower().strip() for s in student_skills.split(',')])
        required_skill_set = set([s.lower().strip() for s in required_skills.split(',')])
        
        if len(required_skill_set) == 0:
            return 0
        
        matched_skills = student_skill_set.intersection(required_skill_set)
        readiness_score = (len(matched_skills) / len(required_skill_set)) * 100
        
        return min(100, int(readiness_score))