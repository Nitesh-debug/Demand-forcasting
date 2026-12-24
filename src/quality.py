"""Lightweight production data-quality and monitoring checks."""
import pandas as pd
def profile(df):
    return pd.DataFrame([{'rows':len(df),'items':df.item_id.nunique(),'date_min':str(df.date.min()),'date_max':str(df.date.max()),'null_sales':int(df.sales.isna().sum()),'negative_sales':int((df.sales<0).sum()),'duplicate_item_day':int(df.duplicated(['item_id','dnum']).sum())}])
