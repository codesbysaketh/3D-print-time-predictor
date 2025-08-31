import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

class PrintTimePredictor:
    def __init__(self, data_path):
        # Read CSV and skip the first row (empty row)
        self.data = pd.read_csv(data_path, skiprows=1)
        self.model = None
        self.scaler = StandardScaler()
        
    def prepare_data(self):
        """Prepare and scale data"""
        # Separate features and target
        X = self.data.iloc[:, 1:6]  # Select 'Design 1' through 'BB vol'
        y = self.data.iloc[:, 6]    # Select 'Y' (target variable)
        
        # Scale features
        X = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=['FSC', 'STL', 'Layers', 'Support', 'BB vol']
        )
        
        # Create stratification bins based on print time
        y_bins = pd.qcut(y, q=5, labels=False)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y_bins
        )
        
        return X_train, X_test, y_train, y_test
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """Train and evaluate model"""
        self.model = LinearRegression()
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_test, y_test, 
            cv=5, 
            scoring='neg_root_mean_squared_error'
        )
        
        print("\nModel Performance:")
        print("-" * 50)
        print(f"Root Mean Squared Error: {rmse:.2f} minutes")
        print(f"R² Score: {r2:.2f}")
        print(f"Average actual print time: {y_test.mean():.2f} minutes")
        print(f"Percentage error: {(rmse / y_test.mean() * 100):.2f}%")
        print(f"Cross-validation RMSE: {-cv_scores.mean():.2f} ± {cv_scores.std()*2:.2f}")
        
        # Visualize predictions
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Time')
        plt.ylabel('Predicted Time')
        plt.title('Actual vs Predicted Time')
        plt.tight_layout()
        plt.show()
        
        # Analyze coefficients
        coef_df = pd.DataFrame({
            'Feature': ['FSC', 'STL', 'Layers', 'Support', 'BB vol'],
            'Coefficient': self.model.coef_
        })
        coef_df = coef_df.sort_values('Coefficient', key=abs, ascending=False)
        
        print("\nModel Coefficients:")
        print(coef_df)
        
        # Visualize coefficients
        plt.figure(figsize=(12, 6))
        sns.barplot(x='Coefficient', y='Feature', data=coef_df)
        plt.title('Feature Coefficients in Linear Regression')
        plt.tight_layout()
        plt.show()
        
        return rmse, r2

def main():
    predictor = PrintTimePredictor('master_data_original.csv')
    
    # Prepare and scale data
    X_train, X_test, y_train, y_test = predictor.prepare_data()
    
    # Train and evaluate model
    rmse, r2 = predictor.train_and_evaluate(X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    main()
