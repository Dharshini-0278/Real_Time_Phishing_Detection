import pandas as pd

from pandas.errors import EmptyDataError, ParserError

from src.config import RAW_DATASET_PATH


def load_raw_data() -> pd.DataFrame:
    """
    Load the original phishing detection dataset.

    Checks whether the dataset exists and can be read,
    and ensures that the loaded DataFrame is not empty.

    Returns:
        pd.DataFrame: Loaded raw phishing dataset.
    """

    # 1. CHECK WHETHER THE DATASET EXISTS
    if not RAW_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATASET_PATH}"
        )

    # 2. LOAD THE RAW DATASET
    try:
        df = pd.read_csv(RAW_DATASET_PATH)

    except EmptyDataError as error:
        raise ValueError(
            "The raw dataset file is empty."
        ) from error

    except ParserError as error:
        raise ValueError(
            "Unable to parse the raw dataset. "
            "Please check the CSV file format."
        ) from error

    # 3. CHECK WHETHER THE DATAFRAME IS EMPTY
    if df.empty:
        raise ValueError(
            "The loaded dataset contains no records."
        )

    # 4. DISPLAY LOADING INFORMATION
    print("\nRAW DATASET LOADED SUCCESSFULLY")
    print("=" * 35)
    print("Dataset location:", RAW_DATASET_PATH)
    print("Dataset shape:", df.shape)
    print("Number of records:", len(df))
    print("Number of columns:", len(df.columns))

    return df