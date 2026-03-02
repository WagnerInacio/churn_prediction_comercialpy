import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(file_path):
    try:
        df = pd.read_csv(file_path)
        logging.info(f"Dados carregados com sucesso de {file_path}")
        return df
    except FileNotFoundError:
        logging.error(f"Arquivo não encontrado: {file_path}")
        raise
    except Exception as e:
        logging.error(f"Erro ao carregar dados: {e}")
        raise

def preprocess_data(df, target_column='Churn'):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    numerical_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include='object').columns.tolist()

    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    logging.info("Pré-processamento de dados configurado.")
    return X, y, preprocessor

def train_model(X_train, y_train, preprocessor):
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42))
    ])

    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [10, 20, None],
        'classifier__min_samples_split': [2, 5]
    }

    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    logging.info(f"Melhores parâmetros encontrados: {grid_search.best_params_}")
    logging.info(f"Melhor ROC AUC no treinamento: {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    logging.info("\nRelatório de Classificação:")
    logging.info(classification_report(y_test, y_pred))
    logging.info(f"ROC AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall)
    best_f1_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_f1_idx]
    logging.info(f"Melhor threshold para F1-score: {best_threshold:.4f}")
    return y_pred, y_proba

def save_model(model, path='model_churn.joblib'):
    joblib.dump(model, path)
    logging.info(f"Modelo salvo em {path}")

def main():
    data_path = 'customer_data.csv'
    
    if not os.path.exists(data_path):
        logging.warning(f"Arquivo de dados '{data_path}' não encontrado. Criando dados de exemplo.")
        sample_data = {
            'CustomerID': range(1, 1001),
            'Age': np.random.randint(18, 70, 1000),
            'Gender': np.random.choice(['Male', 'Female'], 1000),
            'MonthlyCharges': np.random.uniform(20, 120, 1000),
            'TotalCharges': np.random.uniform(100, 5000, 1000),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], 1000),
            'Tenure': np.random.randint(1, 72, 1000),
            'Churn': np.random.choice([0, 1], 1000, p=[0.7, 0.3])
        }
        pd.DataFrame(sample_data).to_csv(data_path, index=False)
        logging.info(f"Dados de exemplo criados em {data_path}")

    df = load_data(data_path)
    X, y, preprocessor = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    logging.info("Dados divididos em conjuntos de treino e teste.")

    model = train_model(X_train, y_train, preprocessor)
    evaluate_model(model, X_test, y_test)
    save_model(model)

if __name__ == "__main__":
    main()
