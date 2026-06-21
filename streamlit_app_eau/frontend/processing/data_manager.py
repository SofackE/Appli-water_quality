from pathlib import Path
import pandas as pd
import streamlit as st
from processing.preprocessing import deal_with_missing_values

ROOT = Path(__file__).resolve().parents[2]
STORAGE = ROOT / "storage"
STORAGE.mkdir(exist_ok=True)

def load_csv(ds):
    return pd.read_csv(ds)

def file_upload():
    file = st.file_uploader("Upload file", type=["csv"])
    if not file:
        st.info("Please upload a CSV file.")
    return file

def column_types(df):
    with st.spinner('Loading data..'):
        df_types = pd.DataFrame(df.dtypes, columns=['Data Type'])
    return df_types.astype(str)

def save_dataset(df, file):
    new_df = deal_with_missing_values(df)
    name = getattr(file, "name", "data.csv")
    output_path = STORAGE / ("preprocessed_" + name)
    new_df.to_csv(output_path, index=False)
    return new_df