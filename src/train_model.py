from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_and_save():
    df = load_data("../data/train.csv")

    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"].map({"Y": 1, "N": 0})   # Convert Y/N → 1/0

    # Preprocessing
    num_features = X.select_dtypes(include=['int64', 'float64']).columns
    cat_features = X.select_dtypes(include=['object']).columns

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import train_test_split

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown="ignore"), cat_features)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(random_state=42)

    # Pipeline
    from sklearn.pipeline import Pipeline
    clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    # Train
    clf.fit(X_train, y_train)

    # ✅ Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save only model + preprocessor separately
    import joblib, os
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "decision_tree.pkl")
    PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor.pkl")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"✅ Model saved at {MODEL_PATH}")
