import numpy as np
import pandas as pd
import json
import pickle
import os
from sklearn.metrics import (
    precision_score,
    recall_score,
    roc_auc_score,
    accuracy_score
)

from sklearn.ensemble import GradientBoostingClassifier
import logging


# ==========================================
# Logger Configuration
# ==========================================

logger = logging.getLogger('feature_engineering')
logger.setLevel(logging.DEBUG)
logger.propagate = False

if not logger.handlers:

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(
        'errors.log',
        mode='a',
        encoding='utf-8'
    )
    file_handler.setLevel(logging.ERROR)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ==========================================
# Load Model
# ==========================================

def load_model(model_path: str) -> GradientBoostingClassifier:

    try:
        with open(model_path, 'rb') as file:
            clf = pickle.load(file)

        logger.info(f"Model loaded successfully from {model_path}")

        return clf

    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        raise

    except pickle.UnpicklingError as e:
        logger.error(f"Error deserializing model: {e}")
        raise

    except EOFError as e:
        logger.error(f"Model file is empty or corrupted: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error loading model: {e}")
        raise


# ==========================================
# Read Testing Data
# ==========================================

def read_test_data(data_path: str) -> pd.DataFrame:

    try:
        test_data = pd.read_csv(data_path)

        if test_data.empty:
            raise ValueError("Testing dataset contains no records.")

        logger.info("Testing data loaded successfully.")
        logger.debug(f"Testing data shape: {test_data.shape}")

        return test_data

    except FileNotFoundError as e:
        logger.error(f"Testing dataset not found: {e}")
        raise

    except pd.errors.EmptyDataError as e:
        logger.error(f"Testing dataset is empty: {e}")
        raise

    except pd.errors.ParserError as e:
        logger.error(f"Error parsing testing dataset: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error reading testing data: {e}")
        raise


# ==========================================
# Separate Features and Target
# ==========================================

def spliting_into_x_y_test(
    test_data: pd.DataFrame
) -> tuple:

    try:
        x_test = test_data.drop(columns=['label'])
        y_test = test_data['label']

        if x_test.empty:
            raise ValueError("Testing features are empty.")

        if y_test.isna().any():
            raise ValueError("Testing labels contain missing values.")

        logger.info("Testing features and target separated successfully.")

        logger.debug(f"X_test shape: {x_test.shape}")
        logger.debug(f"Y_test shape: {y_test.shape}")

        logger.debug(
            f"Class distribution:\n{y_test.value_counts()}"
        )

        return x_test, y_test

    except KeyError as e:
        logger.error(f"Required column not found: {e}")
        raise

    except ValueError as e:
        logger.error(f"Invalid testing data: {e}")
        raise

    except Exception as e:
        logger.error(f"Error separating features and target: {e}")
        raise


# ==========================================
# Validate Feature Names
# ==========================================

def validate_features(
    clf: GradientBoostingClassifier,
    x_test: pd.DataFrame
) -> pd.DataFrame:

    try:
        if hasattr(clf, 'feature_names_in_'):

            expected_features = list(clf.feature_names_in_)

            missing_features = (
                set(expected_features) - set(x_test.columns)
            )

            extra_features = (
                set(x_test.columns) - set(expected_features)
            )

            if missing_features or extra_features:
                raise ValueError(
                    f"Feature mismatch. "
                    f"Missing features: {missing_features}, "
                    f"Extra features: {extra_features}"
                )

            # Maintain the same feature order used during training
            x_test = x_test[expected_features]

        if x_test.shape[1] != clf.n_features_in_:
            raise ValueError(
                "Number of testing features does not match "
                "the number of training features."
            )

        logger.info("Testing features validated successfully.")

        return x_test

    except ValueError as e:
        logger.error(f"Feature validation failed: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error validating features: {e}")
        raise


# ==========================================
# Make Predictions
# ==========================================

def make_prediction(
    clf: GradientBoostingClassifier,
    x_test: pd.DataFrame
) -> np.ndarray:

    try:
        y_pred = clf.predict(x_test)

        logger.info("Model predictions generated successfully.")
        logger.debug(f"Prediction shape: {y_pred.shape}")

        return y_pred

    except ValueError as e:
        logger.error(f"Invalid input data for prediction: {e}")
        raise

    except Exception as e:
        logger.error(f"Error generating predictions: {e}")
        raise


# ==========================================
# Generate Prediction Probabilities
# ==========================================

def make_probability(
    clf: GradientBoostingClassifier,
    x_test: pd.DataFrame
) -> np.ndarray:

    try:
        if len(clf.classes_) != 2:
            raise ValueError(
                "Binary classification model is required."
            )

        y_pred_proba = clf.predict_proba(x_test)[:, 1]

        logger.info("Prediction probabilities generated successfully.")

        logger.debug(
            f"Probability shape: {y_pred_proba.shape}"
        )

        logger.debug(
            f"Positive probability class: {clf.classes_[1]}"
        )

        return y_pred_proba

    except ValueError as e:
        logger.error(f"Invalid probability input: {e}")
        raise

    except AttributeError as e:
        logger.error(f"Model does not support probability prediction: {e}")
        raise

    except Exception as e:
        logger.error(f"Error generating prediction probabilities: {e}")
        raise


# ==========================================
# Calculate Evaluation Metrics
# ==========================================

def calculate_metrics(
    y_test,
    y_pred,
    y_pred_proba
) -> tuple:

    try:
        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        precision = precision_score(
            y_test,
            y_pred,
            average='weighted',
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average='weighted',
            zero_division=0
        )

        if len(np.unique(y_test)) != 2:
            raise ValueError(
                "ROC-AUC requires both classes in the testing data."
            )

        auc = roc_auc_score(
            y_test,
            y_pred_proba
        )

        logger.info("Evaluation metrics calculated successfully.")

        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"ROC-AUC: {auc:.4f}")

        return accuracy, precision, recall, auc

    except ValueError as e:
        logger.error(f"Invalid data while calculating metrics: {e}")
        raise

    except TypeError as e:
        logger.error(f"Invalid data type for evaluation metrics: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error calculating metrics: {e}")
        raise


# ==========================================
# Save Evaluation Metrics
# ==========================================

def save_metrics(
    accuracy: float,
    precision: float,
    recall: float,
    auc: float
) -> None:

    try:
        metric_dict = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'roc_auc': float(auc)
        }

        os.makedirs("reports", exist_ok=True)

        metric_path = os.path.join("reports", "metrics.json")

        with open(metric_path, 'w') as file:
            json.dump(
                metric_dict,
                file,
                indent=4
            )

        logger.info("Evaluation metrics saved to metrics.json.")

    except PermissionError as e:
        logger.error(f"Permission denied while saving metrics: {e}")
        raise

    except TypeError as e:
        logger.error(f"JSON serialization failed: {e}")
        raise

    except OSError as e:
        logger.error(f"Error writing metrics file: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error saving metrics: {e}")
        raise


# ==========================================
# Main Function
# ==========================================

def main() -> None:

    try:
        logger.info("Model evaluation pipeline started.")

        # Load trained model
        clf = load_model('models/model.pkl')

        # Read testing dataset
        test_data = read_test_data(
            './data/processed/test_countvec.csv'
        )

        # Separate features and target
        x_test, y_test = spliting_into_x_y_test(test_data)

        # Validate feature names and order
        x_test = validate_features(clf, x_test)

        # Make predictions
        y_pred = make_prediction(clf, x_test)

        # Generate prediction probabilities
        y_pred_proba = make_probability(clf, x_test)

        # Calculate evaluation metrics
        accuracy, precision, recall, auc = calculate_metrics(
            y_test,
            y_pred,
            y_pred_proba
        )

        # Save evaluation metrics
        save_metrics(
            accuracy,
            precision,
            recall,
            auc
        )

        logger.info(
            "Model evaluation pipeline completed successfully."
        )

    except Exception:
        logger.exception("Model evaluation pipeline failed.")
        raise


if __name__ == "__main__":
    main()
