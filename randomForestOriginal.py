import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

class SimplePrintTimePredictor:
    def __init__(self, data_path):
        # Read CSV and skip the first row (empty row)
        self.data = pd.read_csv(data_path, skiprows=1)
        self.model = None
        self.scaler = StandardScaler()
        
    def prepare_data(self):
        """Prepare data for modeling without feature engineering"""
        # Separate features and target
        # Exclude the first column (index) and 'Model X' column
        X = self.data.iloc[:, 1:6]  # Select 'Design 1' through 'BB vol'
        y = self.data.iloc[:, 6]    # Select 'Y' (target variable)
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=['FSC', 'STL', 'Layers', 'Support', 'BB vol']
        )
        
        # Create stratification bins based on print time
        y_bins = pd.qcut(y, q=5, labels=False)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y_bins
        )
        
        return X_train, X_test, y_train, y_test

    def train_model(self, X_train, y_train):
        """Train the model with best parameters"""
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            max_features=None,
            min_samples_leaf=1,
            min_samples_split=2,
            random_state=42
        )
        self.model.fit(X_train, y_train)
        
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Print results
        print("\nModel Performance Metrics:")
        print("-" * 50)
        print(f"Root Mean Squared Error: {rmse:.2f} minutes")
        print(f"R² Score: {r2:.2f}")
        print(f"Average actual print time: {y_test.mean():.2f} minutes")
        print(f"Percentage error: {(rmse / y_test.mean() * 100):.2f}%")
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            self.model, X_test, y_test, 
            cv=5, 
            scoring='neg_root_mean_squared_error'
        )
        print("\nCross-validation RMSE scores:")
        print(f"Average RMSE: {-cv_scores.mean():.2f} ± {cv_scores.std()*2:.2f}")
        
        # Visualize predictions
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Time')
        plt.ylabel('Predicted Time')
        plt.title('Actual vs Predicted Time')
        plt.tight_layout()
        plt.show()
        
        return rmse, r2
    
    def analyze_feature_importance(self):
        """Analyze and visualize feature importance"""
        feature_importance = pd.DataFrame({
            'feature': ['FSC', 'STL', 'Layers', 'Support', 'BB vol'],
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(10, 6))
        plt.bar(feature_importance['feature'], feature_importance['importance'])
        plt.xticks(rotation=45, ha='right')
        plt.title('Feature Importance in Predicting Time')
        plt.tight_layout()
        plt.show()
        
        return feature_importance

def main():
    # Initialize predictor
    predictor = SimplePrintTimePredictor('master_data_original.csv')
    
    # Prepare data
    X_train, X_test, y_train, y_test = predictor.prepare_data()
    
    # Train model
    predictor.train_model(X_train, y_train)
    
    # Evaluate model
    rmse, r2 = predictor.evaluate_model(X_test, y_test)
    
    # Analyze feature importance
    feature_importance = predictor.analyze_feature_importance()
    print("\nFeature Importance:")
    print(feature_importance)

if __name__ == "__main__":
    main()