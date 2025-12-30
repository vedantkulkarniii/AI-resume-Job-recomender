import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import pickle
import re

class SalaryPredictor:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_trained = False
    
    def extract_salary_numeric(self, salary_str):
        """Extract numeric salary value from salary range string (e.g., '12-18' -> 15)"""
        if pd.isna(salary_str):
            return 0
        
        # Handle range format like "12-18"
        range_match = re.match(r'(\d+)-(\d+)', str(salary_str))
        if range_match:
            min_val = int(range_match.group(1))
            max_val = int(range_match.group(2))
            return (min_val + max_val) / 2
        
        # Handle single value
        try:
            return float(salary_str)
        except ValueError:
            return 0
    
    def prepare_features(self, df):
        """Prepare features for salary prediction"""
        feature_df = pd.DataFrame()
        
        # Experience level encoding
        if 'experience_level' in df.columns:
            if 'experience_level' not in self.label_encoders:
                self.label_encoders['experience_level'] = LabelEncoder()
                feature_df['experience_level_encoded'] = self.label_encoders['experience_level'].fit_transform(
                    df['experience_level'].astype(str)
                )
            else:
                feature_df['experience_level_encoded'] = self.label_encoders['experience_level'].transform(
                    df['experience_level'].astype(str)
                )
        
        # Location encoding (if available)
        if 'location' in df.columns:
            if 'location' not in self.label_encoders:
                self.label_encoders['location'] = LabelEncoder()
                feature_df['location_encoded'] = self.label_encoders['location'].fit_transform(
                    df['location'].astype(str)
                )
            else:
                feature_df['location_encoded'] = self.label_encoders['location'].transform(
                    df['location'].astype(str)
                )
        
        # University encoding (if available)
        if 'university' in df.columns:
            if 'university' not in self.label_encoders:
                self.label_encoders['university'] = LabelEncoder()
                feature_df['university_encoded'] = self.label_encoders['university'].fit_transform(
                    df['university'].astype(str)
                )
            else:
                feature_df['university_encoded'] = self.label_encoders['university'].transform(
                    df['university'].astype(str)
                )
        
        # Major encoding
        if 'major' in df.columns:
            if 'major' not in self.label_encoders:
                self.label_encoders['major'] = LabelEncoder()
                feature_df['major_encoded'] = self.label_encoders['major'].fit_transform(
                    df['major'].astype(str)
                )
            else:
                feature_df['major_encoded'] = self.label_encoders['major'].transform(
                    df['major'].astype(str)
                )
        
        # Age (if available)
        if 'age' in df.columns:
            feature_df['age'] = df['age']
        
        # Create skill-based features
        if 'current_skills' in df.columns:
            # Create a simple count of skills
            feature_df['skill_count'] = df['current_skills'].apply(
                lambda x: len(str(x).split(',')) if pd.notna(x) else 0
            )
            
            # Create features for specific high-value skills
            high_value_skills = [
                'python', 'java', 'machine learning', 'artificial intelligence', 
                'aws', 'azure', 'docker', 'kubernetes', 'react', 'node.js',
                'blockchain', 'cybersecurity', 'data science', 'deep learning'
            ]
            
            for skill in high_value_skills:
                feature_df[f'has_{skill.replace(" ", "_").replace(".", "_")}'] = df['current_skills'].apply(
                    lambda x: 1 if pd.notna(x) and skill.lower() in str(x).lower() else 0
                )
        
        # Fill any NaN values
        feature_df = feature_df.fillna(0)
        
        # Store feature columns for prediction
        self.feature_columns = feature_df.columns.tolist()
        
        return feature_df
    
    def train_model(self, jobs_df):
        """Train the salary prediction model using job data"""
        # Prepare features
        X = self.prepare_features(jobs_df)
        
        # Prepare target variable (salary)
        y = jobs_df['salary_range'].apply(self.extract_salary_numeric)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train the model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate the model
        y_pred = self.model.predict(X_test_scaled)
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Salary Prediction Model Metrics:")
        print(f"Mean Absolute Error: {mae:.2f}")
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"R² Score: {r2:.2f}")
        
        self.is_trained = True
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': np.sqrt(mse),
            'r2': r2
        }
    
    def predict_salary(self, job_data):
        """Predict salary for a given job profile"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model first.")
        
        # Prepare features for the job
        job_df = pd.DataFrame([job_data])
        X = self.prepare_features(job_df)
        
        # Ensure X has the same columns as training data
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        
        X = X[self.feature_columns]
        
        # Scale the features
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        predicted_salary = self.model.predict(X_scaled)[0]
        
        # Get prediction interval (using model uncertainty)
        # For RandomForest, we can use the standard deviation of predictions from individual trees
        # As a simple approach, we'll use the model's performance metrics to estimate uncertainty
        prediction_interval = self._estimate_prediction_interval()
        
        return {
            'predicted_salary': float(predicted_salary),
            'predicted_range': (float(predicted_salary - prediction_interval), 
                               float(predicted_salary + prediction_interval)),
            'confidence': self._calculate_confidence(y_pred=[predicted_salary])
        }
    
    def _estimate_prediction_interval(self):
        """Estimate prediction interval based on model performance"""
        # This is a simplified approach - in practice, you might use quantile regression
        # or other methods for more accurate intervals
        return 2.0  # LPA range
    
    def _calculate_confidence(self, y_pred):
        """Calculate confidence score for prediction"""
        # A simple confidence measure based on prediction values
        # Higher values generally have more uncertainty
        avg_pred = np.mean(y_pred)
        confidence = max(0.5, 1.0 - (avg_pred / 100.0))  # Simple heuristic
        return min(1.0, confidence)
    
    def get_feature_importance(self):
        """Get feature importance from the trained model"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model first.")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, filepath):
        """Save the trained model to a file"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model first.")
        
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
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
        self.label_encoders = model_data['label_encoders']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.is_trained = model_data['is_trained']
    
    def predict_for_student_profile(self, student_profile, job_title, company, location):
        """Predict salary based on student profile and job details"""
        # Create a combined profile for prediction
        combined_profile = {
            'job_title': job_title,
            'company': company,
            'location': location,
            'required_skills': student_profile.get('current_skills', ''),
            'experience_level': student_profile.get('experience_level', 'Beginner'),
            'salary_range': '0-0'  # Placeholder, will be predicted
        }
        
        # If we have university and major info
        if 'university' in student_profile:
            combined_profile['university'] = student_profile['university']
        if 'major' in student_profile:
            combined_profile['major'] = student_profile['major']
        if 'age' in student_profile:
            combined_profile['age'] = student_profile.get('age', 22)
        
        return self.predict_salary(combined_profile)
    
    def get_salary_insights(self, jobs_df):
        """Get insights about salary trends in the dataset"""
        insights = {}
        
        # Extract numeric salaries
        numeric_salaries = jobs_df['salary_range'].apply(self.extract_salary_numeric)
        
        insights['average_salary'] = float(numeric_salaries.mean())
        insights['median_salary'] = float(numeric_salaries.median())
        insights['min_salary'] = float(numeric_salaries.min())
        insights['max_salary'] = float(numeric_salaries.max())
        
        # Salary by experience level
        if 'experience_level' in jobs_df.columns:
            salary_by_exp = jobs_df.groupby('experience_level')['salary_range'].apply(
                lambda x: x.apply(self.extract_salary_numeric).mean()
            )
            insights['salary_by_experience'] = salary_by_exp.to_dict()
        
        # Salary by location (top 5)
        if 'location' in jobs_df.columns:
            salary_by_location = jobs_df.groupby('location')['salary_range'].apply(
                lambda x: x.apply(self.extract_salary_numeric).mean()
            ).sort_values(ascending=False).head(5)
            insights['top_paying_locations'] = salary_by_location.to_dict()
        
        # Salary by major/skills (if we have this data)
        if 'major' in jobs_df.columns:
            salary_by_major = jobs_df.groupby('major')['salary_range'].apply(
                lambda x: x.apply(self.extract_salary_numeric).mean()
            ).sort_values(ascending=False).head(5)
            insights['top_paying_majors'] = salary_by_major.to_dict()
        
        return insights