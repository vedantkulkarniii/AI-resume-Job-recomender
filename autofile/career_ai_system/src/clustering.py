import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pickle

class StudentClustering:
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(tokenizer=self._tokenize_skills, lowercase=True)
        self.pca = PCA(n_components=2)  # For visualization
        self.is_fitted = False
        self.feature_names = None
    
    def _tokenize_skills(self, text):
        """Custom tokenizer for skills that splits by comma and cleans whitespace"""
        if pd.isna(text):
            return []
        # Split by comma and clean up skills
        skills = [skill.strip().lower() for skill in str(text).split(',')]
        return [skill for skill in skills if skill]
    
    def prepare_features(self, students_df):
        """Prepare features for clustering based on skills"""
        # Create skill-based features using TF-IDF
        skills_series = students_df['current_skills'].apply(
            lambda x: ' '.join(self._tokenize_skills(x)) if pd.notna(x) else ''
        )
        
        # Fit and transform the skills data
        skill_features = self.tfidf.fit_transform(skills_series)
        
        # Convert to dense array
        skill_features_dense = skill_features.toarray()
        
        # Get feature names
        self.feature_names = self.tfidf.get_feature_names_out()
        
        # Standardize the features
        scaled_features = self.scaler.fit_transform(skill_features_dense)
        
        return scaled_features
    
    def fit_clustering(self, students_df):
        """Fit the clustering model to student data"""
        # Prepare features
        features = self.prepare_features(students_df)
        
        # Fit K-Means
        cluster_labels = self.kmeans.fit_predict(features)
        
        # Store cluster centers
        self.cluster_centers_ = self.kmeans.cluster_centers_
        
        # Fit PCA for visualization
        pca_features = self.pca.fit_transform(features)
        
        self.is_fitted = True
        
        return cluster_labels, pca_features
    
    def predict_cluster(self, student_skills):
        """Predict cluster for a new student based on their skills"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_clustering first.")
        
        # Transform skills to features
        skills_text = ' '.join(self._tokenize_skills(student_skills))
        skill_features = self.tfidf.transform([skills_text])
        skill_features_dense = skill_features.toarray()
        scaled_features = self.scaler.transform(skill_features_dense)
        
        # Predict cluster
        cluster_label = self.kmeans.predict(scaled_features)[0]
        
        return cluster_label
    
    def get_cluster_insights(self, students_df, cluster_labels):
        """Get insights about each cluster"""
        students_with_clusters = students_df.copy()
        students_with_clusters['cluster'] = cluster_labels
        
        cluster_insights = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_students = students_with_clusters[students_with_clusters['cluster'] == cluster_id]
            
            if len(cluster_students) == 0:
                continue
            
            # Get common skills in the cluster
            all_skills = []
            for skills_str in cluster_students['current_skills']:
                if pd.notna(skills_str):
                    all_skills.extend([skill.strip().lower() for skill in str(skills_str).split(',')])
            
            skill_counts = pd.Series(all_skills).value_counts()
            
            # Get common majors
            common_majors = cluster_students['major'].value_counts().head(3)
            
            # Get average age
            avg_age = cluster_students['age'].mean() if 'age' in cluster_students.columns else 0
            
            # Get experience levels
            exp_levels = cluster_students['experience_level'].value_counts() if 'experience_level' in cluster_students.columns else pd.Series()
            
            cluster_insights[cluster_id] = {
                'size': len(cluster_students),
                'common_skills': skill_counts.head(10).to_dict(),
                'common_majors': common_majors.to_dict(),
                'avg_age': avg_age,
                'experience_levels': exp_levels.to_dict(),
                'students': cluster_students[['name', 'current_skills']].to_dict('records')
            }
        
        return cluster_insights
    
    def visualize_clusters(self, pca_features, cluster_labels, save_path=None):
        """Create a visualization of the clusters"""
        plt.figure(figsize=(12, 8))
        
        scatter = plt.scatter(pca_features[:, 0], pca_features[:, 1], 
                            c=cluster_labels, cmap='viridis', alpha=0.7)
        
        plt.title('Student Clusters Visualization')
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.colorbar(scatter)
        
        if save_path:
            plt.savefig(save_path)
        
        return plt
    
    def get_similar_students(self, student_index, students_df, cluster_labels, n_similar=5):
        """Find students similar to a given student based on cluster membership"""
        student_cluster = cluster_labels[student_index]
        
        # Find all students in the same cluster
        same_cluster_indices = np.where(cluster_labels == student_cluster)[0]
        
        # Remove the student themselves
        similar_indices = [idx for idx in same_cluster_indices if idx != student_index]
        
        # Return top N similar students
        similar_students = students_df.iloc[similar_indices[:n_similar]]
        
        return similar_students[['name', 'current_skills', 'major']].to_dict('records')
    
    def analyze_cluster_composition(self, students_df, cluster_labels):
        """Analyze the composition of each cluster"""
        analysis = {}
        
        for cluster_id in range(self.n_clusters):
            mask = cluster_labels == cluster_id
            cluster_students = students_df[mask]
            
            if len(cluster_students) == 0:
                continue
            
            analysis[cluster_id] = {
                'size': len(cluster_students),
                'percentage': len(cluster_students) / len(students_df) * 100,
                'avg_skills_count': cluster_students['current_skills'].apply(
                    lambda x: len(str(x).split(',')) if pd.notna(x) else 0
                ).mean(),
                'most_common_major': cluster_students['major'].mode().iloc[0] if not cluster_students['major'].mode().empty else 'N/A',
                'avg_age': cluster_students['age'].mean() if 'age' in cluster_students.columns else 0
            }
        
        return analysis
    
    def find_optimal_clusters(self, students_df, max_clusters=10):
        """Find optimal number of clusters using elbow method"""
        features = self.prepare_features(students_df)
        
        inertias = []
        cluster_range = range(1, max_clusters + 1)
        
        for n in cluster_range:
            kmeans = KMeans(n_clusters=n, random_state=42)
            kmeans.fit(features)
            inertias.append(kmeans.inertia_)
        
        # Plot the elbow curve
        plt.figure(figsize=(10, 6))
        plt.plot(cluster_range, inertias, marker='o')
        plt.title('Elbow Method for Optimal Number of Clusters')
        plt.xlabel('Number of Clusters')
        plt.ylabel('Inertia')
        plt.grid(True)
        
        return cluster_range, inertias, plt
    
    def save_model(self, filepath):
        """Save the trained clustering model"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_clustering first.")
        
        model_data = {
            'kmeans': self.kmeans,
            'scaler': self.scaler,
            'tfidf': self.tfidf,
            'pca': self.pca,
            'n_clusters': self.n_clusters,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath):
        """Load a trained clustering model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.kmeans = model_data['kmeans']
        self.scaler = model_data['scaler']
        self.tfidf = model_data['tfidf']
        self.pca = model_data['pca']
        self.n_clusters = model_data['n_clusters']
        self.feature_names = model_data['feature_names']
        self.is_fitted = model_data['is_fitted']
    
    def get_cluster_representative_skills(self, cluster_id, students_df, cluster_labels):
        """Get representative skills for a specific cluster"""
        cluster_mask = cluster_labels == cluster_id
        cluster_students = students_df[cluster_mask]
        
        if len(cluster_students) == 0:
            return {}
        
        # Aggregate all skills in the cluster
        all_skills = []
        for skills_str in cluster_students['current_skills']:
            if pd.notna(skills_str):
                all_skills.extend([skill.strip().lower() for skill in str(skills_str).split(',')])
        
        # Count skill frequencies
        skill_counts = pd.Series(all_skills).value_counts()
        
        return skill_counts.head(10).to_dict()