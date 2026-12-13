import numpy as np
import pandas as pd
import re
import os
import nltk
import logging
import string

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# ==========================================
# Logging Configuration
# ==========================================

logger = logging.getLogger('data_preprocessing')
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
# Fetch Training Data
# ==========================================

def fetch_train_data(data_path: str) -> pd.DataFrame:

    try:
        train_data = pd.read_csv(data_path)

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
        logger.error(f"Unexpected error loading training data: {e}")
        raise


# ==========================================
# Fetch Testing Data
# ==========================================

def fetch_test_data(data_path: str) -> pd.DataFrame:

    try:
        test_data = pd.read_csv(data_path)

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
        logger.error(f"Unexpected error loading testing data: {e}")
        raise


# ==========================================
# Download NLTK Resources
# ==========================================

def downloads() -> None:

    try:
        nltk.download('wordnet', raise_on_error=True)
        nltk.download('stopwords', raise_on_error=True)

        logger.info("NLTK resources are available.")

    except Exception as e:
        logger.error(f"Error downloading NLTK resources: {e}")
        raise


# ==========================================
# Lemmatization
# ==========================================

def lemmatization(text: str) -> str:

    lemmatizer = WordNetLemmatizer()

    text = text.split()

    text = [lemmatizer.lemmatize(y) for y in text]

    return " ".join(text)


# ==========================================
# Remove Stop Words
# ==========================================

def remove_stop_words(text: str) -> str:

    stop_words = set(stopwords.words('english'))

    text = [
        i for i in text.split()
        if i not in stop_words
    ]

    return " ".join(text)


# ==========================================
# Remove Numbers
# ==========================================

def removing_numbers(text: str) -> str:

    text = "".join([
        i for i in text
        if not i.isdigit()
    ])

    return text


# ==========================================
# Lowercase Conversion
# ==========================================

def lower_case(text: str) -> str:

    return text.lower()


# ==========================================
# Remove Punctuation
# ==========================================

def removing_punctuations(text: str) -> str:

    text = re.sub(
        '[%s]' % re.escape(string.punctuation),
        ' ',
        text
    )

    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# ==========================================
# Remove URLs
# ==========================================

def removing_urls(text: str) -> str:

    url_pattern = re.compile(r'https?://\S+|www\.\S+')

    return url_pattern.sub('', text)


# ==========================================
# Remove Small Sentences
# ==========================================

def remove_small_sentences(df: pd.DataFrame) -> None:

    try:
        mask = df['content'].fillna('').str.split().str.len() < 3

        df.loc[mask, 'content'] = np.nan

        logger.debug(
            f"Small sentences marked as missing: {mask.sum()}"
        )

    except KeyError as e:
        logger.error(f"Required column not found: {e}")
        raise

    except Exception as e:
        logger.error(f"Error removing small sentences: {e}")
        raise


# ==========================================
# Normalize Text
# ==========================================

def normalize_text(df: pd.DataFrame) -> pd.DataFrame:

    try:
        df = df.copy()

        if 'content' not in df.columns:
            raise KeyError("Column 'content' not found.")

        # Handle missing values
        df['content'] = df['content'].fillna('').astype(str)

        logger.debug("Text normalization started.")

        # Lowercase conversion
        df['content'] = df['content'].apply(lower_case)
        logger.debug("Lowercase conversion completed.")

        # Remove URLs
        df['content'] = df['content'].apply(removing_urls)
        logger.debug("URL removal completed.")

        # Remove numbers
        df['content'] = df['content'].apply(removing_numbers)
        logger.debug("Number removal completed.")

        # Remove punctuation
        df['content'] = df['content'].apply(removing_punctuations)
        logger.debug("Punctuation removal completed.")

        # Remove stop words
        df['content'] = df['content'].apply(remove_stop_words)
        logger.debug("Stop word removal completed.")

        # Lemmatization
        df['content'] = df['content'].apply(lemmatization)
        logger.debug("Lemmatization completed.")

        logger.info("Text normalization completed successfully.")

        return df

    except KeyError as e:
        logger.error(f"Required column not found: {e}")
        raise

    except LookupError as e:
        logger.error(f"Required NLTK resource not found: {e}")
        raise

    except TypeError as e:
        logger.error(f"Invalid text data type: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error during text normalization: {e}")
        raise


# ==========================================
# Save Processed Data
# ==========================================

def save_data(
    data_path: str,
    train_processed_data: pd.DataFrame,
    test_processed_data: pd.DataFrame
) -> None:

    try:
        os.makedirs(data_path, exist_ok=True)

        train_data_path = os.path.join(
            data_path,
            "train_processed.csv"
        )

        test_data_path = os.path.join(
            data_path,
            "test_processed.csv"
        )

        train_processed_data.to_csv(
            train_data_path,
            index=False
        )

        test_processed_data.to_csv(
            test_data_path,
            index=False
        )

        logger.info(f"Processed training data saved to {train_data_path}")

        logger.info(f"Processed testing data saved to {test_data_path}")

    except PermissionError as e:
        logger.error(f"Permission denied while saving data: {e}")
        raise

    except OSError as e:
        logger.error(f"Error creating directory or saving data: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error while saving data: {e}")
        raise


# ==========================================
# Main Function
# ==========================================

def main() -> None:

    try:
        logger.info("Data preprocessing pipeline started.")

        # Fetch training and testing data
        train_data = fetch_train_data('./data/raw/train.csv')

        test_data = fetch_test_data('./data/raw/test.csv')

        # Download required NLTK resources
        downloads()

        # Normalize training data
        logger.info("Preprocessing training data.")

        train_processed_data = normalize_text(train_data)

        # Normalize testing data
        logger.info("Preprocessing testing data.")

        test_processed_data = normalize_text(test_data)

        # Store processed data
        data_path = os.path.join("data", "interim")

        save_data(
            data_path,
            train_processed_data,
            test_processed_data
        )

        logger.info(
            "Data preprocessing pipeline completed successfully."
        )

    except Exception:
        logger.exception("Data preprocessing pipeline failed.")
        raise


if __name__ == "__main__":
    main()
