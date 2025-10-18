import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

class UnivariateLinearRegression:
    """Univariate Linear Regression: y = mx + b"""
    def __init__(self, learning_rate, n_iterations):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.m = 0 
        self.b = 0 
        self.loss_history = []
    
    def fit(self, x, y):
        """Fit Model using Gradient Descent"""
        n_samples = len(x)

        self.m = 0
        self.b = np.mean(y)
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

    def calculate_mse(self, x, y):
        y_pred = self.predict(x)
        mse = np.mean((y - y_pred) ** 2)
        return mse
    
class MultivariateLinearRegression:
    """Multivariate Linear Regression: y = w1*x1 + w2*x2 + ... + wn*xn + b"""
    def __init__(self, learning_rate, n_iterations):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.b = 0
        self.loss_history = []
    
    def fit(self, X, y):
        """Fit Model using Gradient Descent"""
        n_samples, n_features = X.shape
        
        self.weights = np.ones(n_features)
        self.b = 1
        
        for i in range(self.n_iterations):
            y_pred = np.dot(X, self.weights) + self.b
            
            error = y - y_pred
            weight_gradients = -2 * np.dot(X.T, error) / n_samples
            b_gradient = -2 * np.sum(error) / n_samples
            
            self.weights = self.weights - self.learning_rate * weight_gradients
            self.b = self.b - self.learning_rate * b_gradient
            
            mse = np.mean(error ** 2)
            self.loss_history.append(mse)
        
        return self
    
    def predict(self, X):
        return np.dot(X, self.weights) + self.b
    
    def calculate_r_squared(self, X, y):
        y_pred = self.predict(X)
        mse = np.mean((y - y_pred) ** 2)
        variance = np.var(y)
        r_squared = 1 - (mse / variance)
        return r_squared

    def calculate_mse(self, X, y):
        y_pred = self.predict(X)
        mse = np.mean((y - y_pred) ** 2)
        return mse


def train_univariate_models(x_train, x_test, y_train, y_test, feature_names, learning_rate=0.01, n_iterations=1000):
    results = []
    loss_histories = {}
    for i, feature_name in enumerate(feature_names):
        x_train_feature = x_train[:, i]
        x_test_feature = x_test[:, i]
        
        model = UnivariateLinearRegression(learning_rate=learning_rate, n_iterations=n_iterations)
        model.fit(x_train_feature, y_train)
        
        r2_train = model.calculate_r_squared(x_train_feature, y_train)
        r2_test = model.calculate_r_squared(x_test_feature, y_test)

        mse_test = model.calculate_mse(x_test_feature, y_test)
        
        results.append({
            'feature': feature_name,
            'm': model.m,
            'b': model.b,
            'r2_train': r2_train,
            'r2_test': r2_test,
            'final_mse': model.loss_history[-1],
            'test_mse': mse_test
        })

        loss_histories[feature_name] = model.loss_history

    return results, loss_histories

def train_multivariate_model(x_train, x_test, y_train, y_test, feature_names, learning_rate=0.01, n_iterations=1000):
    model = MultivariateLinearRegression(learning_rate=learning_rate, n_iterations=n_iterations)
    model.fit(x_train, y_train)
    
    r2_train = model.calculate_r_squared(x_train, y_train)
    r2_test = model.calculate_r_squared(x_test, y_test)

    import statsmodels.api as sm
    X_with_intercept = sm.add_constant(x_train)
    ols_model = sm.OLS(y_train, X_with_intercept).fit()
    p_values = ols_model.pvalues[1:]

    mse_test = model.calculate_mse(x_test, y_test)
    
    result = {
        'feature': 'All Features (Multivariate)',
        'b': model.b,
        'r2_train': r2_train,
        'r2_test': r2_test,
        'final_mse': model.loss_history[-1],
        'test_mse': mse_test
    }
    
    for i, feature_name in enumerate(feature_names):
        result[f'weight_{feature_name}'] = model.weights[i]
        result[f'p_value_{feature_name}'] = p_values[i]
    
    return result, model.loss_history

def save_results_to_excel(results_standardized, 
                          results_original, 
                          multivariate_standardized, 
                          multivariate_original, 
                          multivariate_log,
                          output_file):
    df_standardized = pd.DataFrame(results_standardized)
    df_original = pd.DataFrame(results_original)
    
    multivariate_table_std = []
    multivariate_table_std.append({
        'Parameter': 'Intercept (b)',
        'Value': multivariate_standardized['b'],
        'P-Value': ''
    })
    multivariate_table_std.append({
        'Parameter': 'R² (Train)',
        'Value': multivariate_standardized['r2_train'],
        'P-Value': ''
    })
    multivariate_table_std.append({
        'Parameter': 'R² (Test)',
        'Value': multivariate_standardized['r2_test'],
        'P-Value': ''
    })
    multivariate_table_std.append({
        'Parameter': 'Final MSE',
        'Value': multivariate_standardized['final_mse'],
        'P-Value': ''
    })
    multivariate_table_std.append({
        'Parameter': 'MSE (Test)',
        'Value': multivariate_standardized['test_mse'],
        'P-Value': ''
    })
    multivariate_table_std.append({
        'Parameter': '',
        'Value': '',
        'P-Value': ''
    })
    for key in multivariate_standardized.keys():
        if key.startswith('weight_'):
            feature_name = key.replace('weight_', '')
            p_value_key = f'p_value_{feature_name}'
            multivariate_table_std.append({
                'Parameter': feature_name,
                'Value': multivariate_standardized[key],
                'P-Value': multivariate_standardized.get(p_value_key, '')
            })
    df_multivariate_std_formatted = pd.DataFrame(multivariate_table_std)
    
    multivariate_table_orig = []
    multivariate_table_orig.append({
        'Parameter': 'Intercept (b)',
        'Value': multivariate_original['b'],
        'P-Value': ''
    })
    multivariate_table_orig.append({
        'Parameter': 'R² (Train)',
        'Value': multivariate_original['r2_train'],
        'P-Value': ''
    })
    multivariate_table_orig.append({
        'Parameter': 'R² (Test)',
        'Value': multivariate_original['r2_test'],
        'P-Value': ''
    })
    multivariate_table_orig.append({
        'Parameter': 'Final MSE',
        'Value': multivariate_original['final_mse'],
        'P-Value': ''
    })
    multivariate_table_orig.append({
        'Parameter': 'MSE (Test)',
        'Value': multivariate_original['test_mse'],
        'P-Value': ''
    })
    multivariate_table_orig.append({
        'Parameter': '',
        'Value': '',
        'P-Value': ''
    })
    for key in multivariate_original.keys():
        if key.startswith('weight_'):
            feature_name = key.replace('weight_', '')
            p_value_key = f'p_value_{feature_name}'
            multivariate_table_orig.append({
                'Parameter': feature_name,
                'Value': multivariate_original[key],
                'P-Value': multivariate_original.get(p_value_key, '')
            })
    df_multivariate_orig_formatted = pd.DataFrame(multivariate_table_orig)

    multivariate_table_log = []
    multivariate_table_log.append({
        'Parameter': 'Intercept (b)',
        'Value': multivariate_log['b'],
        'P-Value': ''
    })
    multivariate_table_log.append({
        'Parameter': 'R² (Train)',
        'Value': multivariate_log['r2_train'],
        'P-Value': ''
    })
    multivariate_table_log.append({
        'Parameter': 'R² (Test)',
        'Value': multivariate_log['r2_test'],
        'P-Value': ''
    })
    multivariate_table_log.append({
        'Parameter': 'Final MSE',
        'Value': multivariate_log['final_mse'],
        'P-Value': ''
    })
    multivariate_table_log.append({
        'Parameter': 'MSE (Test)',
        'Value': multivariate_log['test_mse'],
        'P-Value': ''
    })
    multivariate_table_log.append({
        'Parameter': '',
        'Value': '',
        'P-Value': ''
    })
    for key in multivariate_log.keys():
        if key.startswith('weight_'):
            feature_name = key.replace('weight_', '')
            p_value_key = f'p_value_{feature_name}'
            multivariate_table_log.append({
                'Parameter': feature_name,
                'Value': multivariate_log[key],
                'P-Value': multivariate_log.get(p_value_key, '')
            })
    df_multivariate_log_formatted = pd.DataFrame(multivariate_table_log)
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df_standardized.to_excel(writer, sheet_name='Normalized Data', index=False)
        df_original.to_excel(writer, sheet_name='Original Data', index=False)
        df_multivariate_std_formatted.to_excel(writer, sheet_name='Multivariate - Normalized', index=False)
        df_multivariate_orig_formatted.to_excel(writer, sheet_name='Multivariate - Original', index=False)
        df_multivariate_log_formatted.to_excel(writer, sheet_name='Multivariate - Log Transform', index=False)
        

def save_loss_history_to_excel(loss_histories_standardized, 
                               loss_histories_original, 
                               multivariate_loss_std, 
                               multivariate_loss_orig, 
                               multivariate_loss_log,
                               output_file):
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        loss_df_standardized = pd.DataFrame(loss_histories_standardized)
        loss_df_standardized.insert(0, 'Iteration', range(1, len(loss_df_standardized) + 1))
        loss_df_standardized.to_excel(writer, sheet_name='Loss History - Normalized', index=False)
        
        loss_df_original = pd.DataFrame(loss_histories_original)
        loss_df_original.insert(0, 'Iteration', range(1, len(loss_df_original) + 1))
        loss_df_original.to_excel(writer, sheet_name='Loss History - Original', index=False)
        
        loss_df_multi_std = pd.DataFrame({
            'Iteration': range(1, len(multivariate_loss_std) + 1),
            'All Features (Multivariate)': multivariate_loss_std
        })
        loss_df_multi_std.to_excel(writer, sheet_name='Loss History - Multi Norm', index=False)
        
        loss_df_multi_orig = pd.DataFrame({
            'Iteration': range(1, len(multivariate_loss_orig) + 1),
            'All Features (Multivariate)': multivariate_loss_orig
        })
        loss_df_multi_orig.to_excel(writer, sheet_name='Loss History - Multi Orig', index=False)

        loss_df_multi_log = pd.DataFrame({
            'Iteration': range(1, len(multivariate_loss_log) + 1),
            'All Features (Multivariate)': multivariate_loss_log
        })
        loss_df_multi_log.to_excel(writer, sheet_name='Loss History - Multi Log', index=False)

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

x_train_log = np.log(x_train + 1)
x_test_log = np.log(x_test + 1)

# get list of feature names
feature_names = df.columns[:-1].tolist()

results_standardized, loss_histories_standardized = train_univariate_models(
    x_train_standardized, 
    x_test_standardized, 
    y_train, 
    y_test, 
    feature_names,
    learning_rate=0.01, 
    n_iterations=1000
)

results_original, loss_histories_original = train_univariate_models(
    x_train_original,
    x_test_original,
    y_train,
    y_test,
    feature_names,
    learning_rate=0.000001,
    n_iterations=10000  
)

multivariate_standardized, multivariate_loss_std = train_multivariate_model(
    x_train_standardized,
    x_test_standardized,
    y_train,
    y_test,
    feature_names,
    learning_rate=0.01,
    n_iterations=1000
)

multivariate_original, multivariate_loss_orig = train_multivariate_model(
    x_train_original,
    x_test_original,
    y_train,
    y_test,
    feature_names,
    learning_rate=0.0000001,
    n_iterations=5000
)

multivariate_log, multivariate_loss_log = train_multivariate_model(
    x_train_log,
    x_test_log,
    y_train,
    y_test,
    feature_names,
    learning_rate=0.005,
    n_iterations=5000
)


save_results_to_excel(results_standardized, 
                      results_original, 
                      multivariate_standardized, 
                      multivariate_original,
                      multivariate_log,
                      'model_results.xlsx')
save_loss_history_to_excel(loss_histories_standardized, 
                           loss_histories_original,
                           multivariate_loss_std, 
                           multivariate_loss_orig,
                           multivariate_loss_log,
                           'loss_history.xlsx')




