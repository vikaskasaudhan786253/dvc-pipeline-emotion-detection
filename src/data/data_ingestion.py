import pandas as pd
import os
import yaml
import logging

from sklearn.model_selection import train_test_split


# ==========================================
# Logging Configuration
# ==========================================

logger = logging.getLogger('data_ingestion')
logger.setLevel(logging.DEBUG)
logger.propagate = False

if not logger.handlers:

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    # File handler
    file_handler = logging.FileHandler(
        'errors.log',
        mode='a',
        encoding='utf-8'
    )
    file_handler.setLevel(logging.ERROR)

    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    # Add handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ==========================================
# Load Parameters
# ==========================================

def load_params(params_path: str) -> float:

    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)

        test_size = params['data_ingestion']['test_size']

        logger.debug(f"Parameters retrieved from {params_path}")
        logger.debug(f"Test size: {test_size}")

        return test_size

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
        logger.error(f"Unexpected error while loading parameters: {e}")
        raise


# ==========================================
# Read Data
# ==========================================

def read_data(data_path: str) -> pd.DataFrame:

    try:
        df = pd.read_csv(data_path)

        logger.info(f"Dataset loaded from {data_path}")
        logger.debug(f"Dataset shape: {df.shape}")

        return df

    except FileNotFoundError as e:
        logger.error(f"Dataset not found: {e}")
        raise

    except pd.errors.EmptyDataError as e:
        logger.error(f"Dataset is empty: {e}")
        raise

    except pd.errors.ParserError as e:
        logger.error(f"Error parsing CSV file: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error while reading data: {e}")
        raise


# ==========================================
# Process Data
# ==========================================

def process_data(df: pd.DataFrame) -> pd.DataFrame:

    try:
        df = df.drop(columns=['tweet_id'])

        final_df = df[
            df['sentiment'].isin(['happiness', 'sadness'])
        ].copy()

        final_df['sentiment'] = final_df['sentiment'].map({
            'happiness': 1,
            'sadness': 0
        })

        if final_df.empty:
            raise ValueError("No records found after filtering.")

        logger.info("Data processed successfully.")
        logger.debug(f"Processed data shape: {final_df.shape}")
        logger.debug(
            f"Class distribution:\n{final_df['sentiment'].value_counts()}"
        )

        return final_df

    except KeyError as e:
        logger.error(f"Required column not found: {e}")
        raise

    except ValueError as e:
        logger.error(f"Invalid data: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error while processing data: {e}")
        raise


# ==========================================
# Save Data
# ==========================================

def save_data(
    data_path: str,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame
) -> None:

    try:
        os.makedirs(data_path, exist_ok=True)

        train_path = os.path.join(data_path, "train.csv")
        test_path = os.path.join(data_path, "test.csv")

        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)

        logger.info(f"Training data saved to {train_path}")
        logger.info(f"Testing data saved to {test_path}")

    except PermissionError as e:
        logger.error(f"Permission denied while saving data: {e}")
        raise

    except OSError as e:
        logger.error(f"Error creating directory or saving files: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error while saving data: {e}")
        raise


# ==========================================
# Main Function
# ==========================================

def main() -> None:

    try:
        logger.info("Data ingestion pipeline started.")

        # Load parameters
        test_size = load_params('params.yaml')

        # Read dataset
        df = read_data('tweet_emotions.csv')

        # Process dataset
        final_df = process_data(df)

        # Split dataset
        train_data, test_data = train_test_split(
            final_df,
            test_size=test_size,
            random_state=42
        )

        logger.info("Train-test split completed.")
        logger.debug(f"Training data shape: {train_data.shape}")
        logger.debug(f"Testing data shape: {test_data.shape}")

        # Save dataset
        data_path = os.path.join("data", "raw")

        save_data(data_path, train_data, test_data)

        logger.info("Data ingestion pipeline completed successfully.")

    except Exception:
        logger.exception("Data ingestion pipeline failed.")
        raise


if __name__ == "__main__":
    main()
