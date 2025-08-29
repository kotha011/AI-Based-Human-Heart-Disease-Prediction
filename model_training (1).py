# model_training.py
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from data_processing import load_and_preprocess_data

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess_data('heart.csv')

# Feature identification
categorical_features = X_train.select_dtypes(include='object').columns.tolist()
numerical_features = X_train.select_dtypes(include='number').columns.tolist()

# Preprocessor
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numerical_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

# Define classifiers
models = {
    'logistic_regression_model.pkl': LogisticRegression(max_iter=1000),
    'random_forest_model.pkl': RandomForestClassifier(),
    'svm_model.pkl': SVC(probability=True)
}

# Train, evaluate, and save each model
for filename, model in models.items():
    print(f"\nTraining {filename.replace('_model.pkl', '').replace('_', ' ').title()}")

    # Create pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Predict & Evaluate
    y_pred = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save model
    with open(filename, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Model saved to {filename}")
