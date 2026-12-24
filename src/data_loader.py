import pandas as pd

from src import config

def transform_label(df: pd.DataFrame) -> pd.DataFrame:
    df['label'] = df["label"].map({"ham": 0, "spam": 1})
    return df

def load_data(train=config.TRAIN_PATH,
              test=config.TEST_PATH,
              val=config.VAL_PATH) \
        -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_train = pd.read_csv(train)
    df_test = pd.read_csv(test)
    df_val = pd.read_csv(val)

    return (
        transform_label(df_train),
        transform_label(df_test),
        transform_label(df_val)
    )

def return_X_y(data: pd.DataFrame):
    return data['text'], data['label']
