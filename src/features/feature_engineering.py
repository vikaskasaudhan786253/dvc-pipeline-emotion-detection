import numpy as np
import pandas as pd
import os
import yaml

from sklearn.feature_extraction.text import CountVectorizer
import logging


# ==========================================
# Logging Configuration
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

def load_params(params_path: str) -> int:

    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)

        max_features = params['feature_engineering']['max_features']

        logger.debug(f"Parameters loaded from {params_path}")
        logger.debug(f"Max features: {max_features}")

        return max_features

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

def read_train_data(train_path: str) -> pd.DataFrame:

    try:
        train_data = pd.read_csv(train_path)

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

    except Exception as e:
        logger.error(f"Unexpected error reading training data: {e}")
        raise


# ==========================================
# Read Testing Data
# ==========================================

def read_test_data(test_path: str) -> pd.DataFrame:

    try:
        test_data = pd.read_csv(test_path)

        logger.info("Testing data loaded successfully.")
        logger.debug(f"Testing data shape: {test_data.shape}")

        return test_data

    except FileNotFoundError as e:
        logger.error(f"Testing data not found: {e}")
        raise

    except pd.errors.EmptyDataError as e:
        logger.error(f"Testing data is empty: {e}")
        raise

    except pd.errors.ParserError as e:
        logger.error(f"Error parsing testing data: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error reading testing data: {e}")
        raise


# ==========================================
# Handle Missing Values
# ==========================================

def filling_missing_value(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame
) -> None:

    try:
        train_data['content'] = train_data['content'].fillna('').astype(str)
        test_data['content'] = test_data['content'].fillna('').astype(str)

        # Validate target labels
        if train_data['sentiment'].isna().any():
            raise ValueError("Training data contains missing target labels.")

        if test_data['sentiment'].isna().any():
            raise ValueError("Testing data contains missing target labels.")

        logger.info("Missing values handled successfully.")

    except KeyError as e:
        logger.error(f"Required column not found: {e}")
        raise

    except ValueError as e:
        logger.error(f"Invalid data: {e}")
        raise

    except Exception as e:
        logger.error(f"Error handling missing values: {e}")
        raise


# ==========================================
# Separate Features and Target
# ==========================================

def separating_train_and_test(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame
) -> tuple:

    try:
        x_train = train_data['content'].values
        y_train = train_data['sentiment'].values

        x_test = test_data['content'].values
        y_test = test_data['sentiment'].values

        logger.info("Features and target separated successfully.")

        logger.debug(f"X_train shape: {x_train.shape}")
        logger.debug(f"Y_train shape: {y_train.shape}")
        logger.debug(f"X_test shape: {x_test.shape}")
        logger.debug(f"Y_test shape: {y_test.shape}")

        return x_train, y_train, x_test, y_test

    except KeyError as e:
        logger.error(f"Required column not found: {e}")
        raise

    except Exception as e:
        logger.error(f"Error separating features and target: {e}")
        raise


# ==========================================
# Initialize CountVectorizer
# ==========================================

def apply_vectorizer(max_features: int) -> CountVectorizer:

    try:
        if (
            isinstance(max_features, bool)
            or not isinstance(max_features, int)
            or max_features <= 0
        ):
            raise ValueError("max_features must be a positive integer.")

        vectorizer = CountVectorizer(
            max_features=max_features
        )

        logger.info("CountVectorizer initialized successfully.")
        logger.debug(f"Maximum features: {max_features}")

        return vectorizer

    except ValueError as e:
        logger.error(f"Invalid vectorizer parameters: {e}")
        raise

    except Exception as e:
        logger.error(f"Error initializing CountVectorizer: {e}")
        raise


# ==========================================
# Transform Text into Bag of Words
# ==========================================

def transforming_data(
    vectorizer: CountVectorizer,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray
) -> tuple:

    try:
        # Fit and transform training data
        x_train_countvec = vectorizer.fit_transform(x_train)

        logger.info("Training data vectorization completed.")

        # Transform testing data using the same vocabulary
        x_test_countvec = vectorizer.transform(x_test)

        logger.info("Testing data vectorization completed.")

        # Convert sparse matrices into DataFrames
        train_df = pd.DataFrame(x_train_countvec.toarray())
        train_df['label'] = y_train

        test_df = pd.DataFrame(x_test_countvec.toarray())
        test_df['label'] = y_test

        logger.debug(f"Training feature shape: {x_train_countvec.shape}")
        logger.debug(f"Testing feature shape: {x_test_countvec.shape}")

        logger.debug(f"Training DataFrame shape: {train_df.shape}")
        logger.debug(f"Testing DataFrame shape: {test_df.shape}")

        logger.info("Data transformation completed successfully.")

        return train_df, test_df

    except ValueError as e:
        logger.error(f"Invalid data during vectorization: {e}")
        raise

    except MemoryError as e:
        logger.error(f"Insufficient memory during vectorization: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error transforming data: {e}")
        raise


# ==========================================
# Save Feature Data
# ==========================================

def save_data(
    data_path: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> None:

    try:
        os.makedirs(data_path, exist_ok=True)

        train_path = os.path.join(data_path, "train_countvec.csv")
        test_path = os.path.join(data_path, "test_countvec.csv")

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        logger.info(f"Training features saved to {train_path}")
        logger.info(f"Testing features saved to {test_path}")

    except PermissionError as e:
        logger.error(f"Permission denied while saving data: {e}")
        raise

    except OSError as e:
        logger.error(f"Error creating directory or saving files: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error saving feature data: {e}")
        raise


# ==========================================
# Main Function
# ==========================================

def main() -> None:

    try:
        logger.info("Feature engineering pipeline started.")

        # Load parameters
        max_features = load_params('params.yaml')

        # Read training and testing data
        train_data = read_train_data(
            './data/interim/train_processed.csv'
        )

        test_data = read_test_data(
            './data/interim/test_processed.csv'
        )

        # Handle missing values
        filling_missing_value(train_data, test_data)

        # Separate features and target
        x_train, y_train, x_test, y_test = separating_train_and_test(
            train_data,
            test_data
        )

        # Initialize vectorizer
        vectorizer = apply_vectorizer(max_features)

        # Transform data
        train_df, test_df = transforming_data(
            vectorizer,
            x_train,
            x_test,
            y_train,
            y_test
        )

        # Save feature data
        data_path = os.path.join("data", "processed")

        save_data(data_path, train_df, test_df)

        logger.info(
            "Feature engineering pipeline completed successfully."
        )

    except Exception:
        logger.exception("Feature engineering pipeline failed.")
        raise


if __name__ == "__main__":
    main()
