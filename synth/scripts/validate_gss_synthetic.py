import pandas as pd

def read(path): return pd.read_csv(path,dtype=str,keep_default_na=False)
