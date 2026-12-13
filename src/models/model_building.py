import pandas as pd
import pickle
import yaml
import os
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
# Load Parameters
# ==========================================

def load_params(params_path: str) -> tuple:

    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)

        n_estimators = params['model_building']['n_estimators']
        learning_rate = params['model_building']['learning_rate']

        logger.info("Model parameters loaded successfully.")
        logger.debug(f"n_estimators: {n_estimators}")
        logger.debug(f"learning_rate: {learning_rate}")

        return n_estimators, learning_rate

    except FileNotFoundError as e:
        logger.error(f"Parameters file not found: {e}")
        raise

    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file: {e}")
        raise

    except (KeyError, TypeError) as e:
        logger.error(f"Invalid parameter structure: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error loading parameters: {e}")
        raise


# ==========================================
# Read Training Data
# ==========================================

def read_data(data_path: str) -> pd.DataFrame:

    try:
        train_data = pd.read_csv(data_path)

        if train_data.empty:
            raise ValueError("Training dataset contains no records.")

        logger.info("Training data loaded successfully.")
        logger.debug(f"Training data shape: {train_data.shape}")

        return train_data

    except FileNotFoundError as e:
        logger.error(f"Training data not found: {e}")
        raise

    except pd.errors.EmptyDataError as e:
        logger.error(f"Training data is empty: {e}")
        raise

    except pd.errors.ParserError as e:
        logger.error(f"Error parsing training data: {e}")
        raise

    except ValueError as e:
        logger.error(f"Invalid training data: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error reading training data: {e}")
        raise


# ==========================================
# Separate Features and Target
# ==========================================

def spliting_into_train_test(
    train_data: pd.DataFrame
) -> tuple:

    try:
        x_train = train_data.drop(columns=['label'])
        y_train = train_data['label']

        if x_train.empty:
            raise ValueError("Training features are empty.")

        if y_train.isna().any():
            raise ValueError("Target variable contains missing values.")

        if y_train.nunique() < 2:
            raise ValueError("Training data must contain at least two classes.")

        logger.info("Features and target separated successfully.")

        logger.debug(f"X_train shape: {x_train.shape}")
        logger.debug(f"Y_train shape: {y_train.shape}")

        logger.debug(
            f"Class distribution:\n{y_train.value_counts()}"
        )

        return x_train, y_train

    except KeyError as e:
        logger.error(f"Required column not found: {e}")
        raise

    except ValueError as e:
        logger.error(f"Invalid training data: {e}")
        raise

    except Exception as e:
        logger.error(f"Error separating features and target: {e}")
        raise


# ==========================================
# Train Model
# ==========================================

def train_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int,
    learning_rate: float
) -> GradientBoostingClassifier:

    try:
        # Validate model parameters
        if (
            isinstance(n_estimators, bool)
            or not isinstance(n_estimators, int)
            or n_estimators <= 0
        ):
            raise ValueError("n_estimators must be a positive integer.")

        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not learning_rate > 0
        ):
            raise ValueError("learning_rate must be a positive number.")

        logger.info("GradientBoostingClassifier training started.")

        clf = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=42
        )

        clf.fit(x_train, y_train)

        logger.info("Model training completed successfully.")
        logger.debug(f"Model parameters: {clf.get_params()}")
        logger.debug(f"Model classes: {clf.classes_}")

        return clf

    except ValueError as e:
        logger.error(f"Invalid parameters or training data: {e}")
        raise

    except TypeError as e:
        logger.error(f"Invalid data type during model training: {e}")
        raise

    except MemoryError as e:
        logger.error(f"Insufficient memory during model training: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error during model training: {e}")
        raise


# ==========================================
# Save Model
# ==========================================

def save_model(clf: GradientBoostingClassifier) -> None:

    try:
        os.makedirs("models", exist_ok=True)

        model_path = os.path.join("models", "model.pkl")

        with open(model_path, 'wb') as file:
            pickle.dump(clf, file)

        logger.info(f"Model saved successfully to {model_path}")

    except PermissionError as e:
        logger.error(f"Permission denied while saving model: {e}")
        raise

    except pickle.PicklingError as e:
        logger.error(f"Model serialization failed: {e}")
        raise

    except OSError as e:
        logger.error(f"Error writing model file: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error while saving model: {e}")
        raise


# ==========================================
# Main Function
# ==========================================

def main() -> None:

    try:
        logger.info("Model building pipeline started.")

        # Load parameters
        n_estimators, learning_rate = load_params('params.yaml')

        # Read training data
        train_data = read_data('./data/processed/train_countvec.csv')

        # Separate features and target
        x_train, y_train = spliting_into_train_test(train_data)

        # Train model
        clf = train_model(
            x_train,
            y_train,
            n_estimators,
            learning_rate
        )

        # Save trained model
        save_model(clf)

        logger.info("Model building pipeline completed successfully.")

    except Exception:
        logger.exception("Model building pipeline failed.")
        raise


if __name__ == "__main__":
    main()
