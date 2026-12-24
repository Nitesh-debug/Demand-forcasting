from pathlib import Path
import pytest
import pandas as pd
def test_raw_files_exist():
    root=Path(__file__).parents[1]/'data/raw'
    if not root.exists():
        pytest.skip('Raw M5 data is intentionally excluded from GitHub; provide data/raw locally to run the full pipeline.')
    assert all((root/x).exists() for x in ['calendar.csv','sales_train_evaluation.csv','sell_prices.csv'])
def test_metrics_schema():
    p=Path(__file__).parents[1]/'reports/metrics.csv'
    if p.exists(): assert {'model','MAE','RMSSE','WAPE','bias'} <= set(pd.read_csv(p).columns)
def test_config_exists():
    assert (Path(__file__).parents[1]/'config.yaml').exists()
def test_no_future_lag_features():
    df=Path(__file__).parents[1]/'data/processed/ca1_foods_features.parquet'
    if df.exists():
        x=pd.read_parquet(df).sort_values(['item_id','dnum'])
        for _,g in x.groupby('item_id'):
            g=g.sort_values('dnum')
            if len(g)>28:
                assert (g.lag_28.iloc[28:].to_numpy()==g.sales.iloc[:-28].to_numpy()).all()
