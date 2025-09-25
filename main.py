import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class UnivariateLinearRegression:
    """Univariate Linear Regression: y = mx + b"""
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.m = 0 
        self.b = 0 
        self.loss_history = []
    
    def fit(self, x, y):
        """Fit Model using Gradient Descent"""
        n_samples = len(x)

        self.m = 1
        self.b = 1
        for i in range(self.n_iterations):
            m_gradient = 0
            b_gradient = 0
            
            for j in range(n_samples):
                error = y[j] - (self.m * x[j] + self.b)
                m_gradient += -2 * x[j] * error
                b_gradient += -2 * error
            
            self.m = self.m - self.learning_rate * m_gradient / n_samples
            self.b = self.b - self.learning_rate * b_gradient / n_samples
            
            # Track loss history
            y_pred = self.m * x + self.b
            mse = np.mean((y - y_pred) ** 2)
            self.loss_history.append(mse)
        
        return self
        
    def predict(self, x):
        return self.m * x + self.b
    
    def calculate_r_squared(self, x, y):
        y_pred = self.predict(x)
        mse = np.mean((y - y_pred) ** 2)
        variance = np.var(y)
        r_squared = 1 - (mse / variance)
        return r_squared


def train_univariate_models(x_train, x_test, y_train, y_test, feature_names, learning_rate=0.01, n_iterations=1000):
    results = []
    for i, feature_name in enumerate(feature_names):
        x_train_feature = x_train[:, i]
        x_test_feature = x_test[:, i]
        
        model = UnivariateLinearRegression(learning_rate=learning_rate, n_iterations=n_iterations)
        model.fit(x_train_feature, y_train)
        
        r2_train = model.calculate_r_squared(x_train_feature, y_train)
        r2_test = model.calculate_r_squared(x_test_feature, y_test)
        
        results.append({
            'feature': feature_name,
            'm': model.m,
            'b': model.b,
            'r2_train': r2_train,
            'r2_test': r2_test,
            'final_mse': model.loss_history[-1]
        })
    return results

df = pd.read_excel('Concrete_Data.xls')

# create training and testing data
test_indices = range(501, 631)
train_indices = [i for i in range(len(df)) if i not in test_indices]
train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()

# features and target of training data
x_train = train_df.iloc[:, :-1].values
y_train = train_df.iloc[:, -1].values

# features and target of test data
x_test = test_df.iloc[:, :-1].values
y_test = test_df.iloc[:, -1].values

# original features
x_train_original = x_train.copy()
x_test_original = x_test.copy()

# z-score normalization
scaler_standard = StandardScaler()
x_train_standardized = scaler_standard.fit_transform(x_train)
x_test_standardized = scaler_standard.transform(x_test)

# get list of feature names
feature_names = df.columns[:-1].tolist()
target_name = df.columns[-1]

results_standardized = train_univariate_models(
    x_train_standardized, 
    x_test_standardized, 
    y_train, 
    y_test, 
    feature_names,
    learning_rate=0.1, 
    n_iterations=10000
)

results_original = train_univariate_models(
    x_train_original, 
    x_test_original, 
    y_train, 
    y_test, 
    feature_names,
    learning_rate=0.00001,  
    n_iterations=5000
)

print("Normalized data result:")
for result in results_standardized:
    print(f"Feature: {result['feature']}")
    print(f"  m: {result['m']:.6f}")
    print(f"  b: {result['b']:.6f}")
    print(f"  train R²: {result['r2_train']:.6f}")
    print(f"  test R²: {result['r2_test']:.6f}")
    print(f"  MSE: {result['final_mse']:.6f}")

print("-" * 70)
print("Original data result:")
for result in results_original:
    print(f"Feature: {result['feature']}")
    print(f"  m: {result['m']:.6f}")
    print(f"  b: {result['b']:.6f}")
    print(f"  train R²: {result['r2_train']:.6f}")
    print(f"  test R²: {result['r2_test']:.6f}")
    print(f"  MSE: {result['final_mse']:.6f}")