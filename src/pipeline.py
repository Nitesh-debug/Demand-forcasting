"""End-to-end M5 pipeline; keeps raw CSVs read-only and writes compact outputs."""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
try:
    import lightgbm as lgb
except ImportError: lgb = None

ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw'; OUT=ROOT/'data/processed'; REP=ROOT/'reports'; OUT.mkdir(parents=True,exist_ok=True); (REP/'figures').mkdir(parents=True,exist_ok=True)
SEED=42
def load_data():
    cal=pd.read_csv(RAW/'calendar.csv'); cal['dnum']=cal['d'].str[2:].astype(int); cal['date']=pd.to_datetime(cal['date'])
    sales=pd.read_csv(RAW/'sales_train_evaluation.csv'); sales=sales[(sales.store_id=='CA_1')&(sales.cat_id=='FOODS')].copy()
    long=sales.melt(id_vars=['id','item_id','dept_id','cat_id','store_id','state_id'],var_name='d',value_name='sales'); long['dnum']=long['d'].str[2:].astype(int)
    df=long.merge(cal[['d','dnum','date','wday','month','year','event_name_1','event_type_1','snap_CA','wm_yr_wk']],on=['d','dnum'],how='left')
    prices=pd.read_csv(RAW/'sell_prices.csv'); prices=prices[prices.store_id=='CA_1']; df=df.merge(prices,on=['store_id','item_id','wm_yr_wk'],how='left'); df['sell_price']=df['sell_price'].ffill().fillna(0)
    return df
def features(df):
    df=df.sort_values(['item_id','dnum']).copy(); g=df.groupby('item_id',sort=False)['sales']
    for lag in [1,7,14,28,56]: df[f'lag_{lag}']=g.shift(lag)
    for w in [7,28]: df[f'roll_{w}']=g.transform(lambda x:x.shift(1).rolling(w,min_periods=1).mean())
    df['event']=df.event_name_1.notna().astype(int); df['dow']=df.date.dt.dayofweek; df['price_missing']=df.sell_price.eq(0).astype(int)
    return df
def metrics(y,p,train=None):
    y=np.asarray(y); p=np.asarray(p); w=np.abs(y).sum(); scale=np.mean(np.abs(np.diff(train))) if train is not None and len(train)>1 else 1
    return {'MAE':float(mean_absolute_error(y,p)),'RMSSE':float(np.sqrt(mean_squared_error(y,p))/max(scale,1e-6)),'WAPE':float(np.abs(y-p).sum()/max(w,1)),'bias':float((p-y).sum()/max(w,1))}
def run():
    df=features(load_data()); df.to_parquet(OUT/'ca1_foods_features.parquet',index=False)
    cols=['lag_1','lag_7','lag_14','lag_28','lag_56','roll_7','roll_28','wday','month','year','event','snap_CA','sell_price','price_missing']; df=df.dropna(subset=cols).copy(); train=df[df.dnum<1914]; test=df[(df.dnum>=1914)&(df.dnum<=1941)]
    results=[]
    for name, pred in [('seasonal_naive',test.lag_7),('moving_average',test.roll_7)]: results.append({'model':name,**metrics(test.sales,pred,train.sales)})
    X,y=train[cols].astype('float32'),train.sales.astype('float32'); Xt=test[cols].astype('float32')
    models=[('ridge',make_pipeline(StandardScaler(),Ridge(alpha=10)),{})]
    if lgb: models += [('lightgbm_mae',lgb.LGBMRegressor(objective='mae',n_estimators=300,learning_rate=.05,random_state=SEED,verbosity=-1,n_jobs=1),{}),('lightgbm_tweedie',lgb.LGBMRegressor(objective='tweedie',n_estimators=300,learning_rate=.05,random_state=SEED,verbosity=-1,n_jobs=1),{})]
    try:
        import mlflow
        mlflow.set_tracking_uri(f'sqlite:///{ROOT / "mlflow.db"}'); mlflow.set_experiment('m5_ca1_foods')
    except Exception: mlflow=None
    for name,m,_ in models:
        if mlflow: mlflow.start_run(run_name=name); mlflow.log_param('features',len(cols)); mlflow.log_param('horizon',28)
        fitX, fity = X, y
        if name.startswith('lightgbm') and len(X)>100000:
            idx=np.random.default_rng(SEED).choice(len(X),100000,replace=False); fitX, fity=X.iloc[idx], y.iloc[idx]
        if name.startswith('lightgbm'):
            fitX=np.ascontiguousarray(fitX.to_numpy(dtype=np.float64)); fity=np.ascontiguousarray(fity.to_numpy(dtype=np.float64))
        m.fit(fitX,fity); p=np.maximum(0,m.predict(Xt)); score=metrics(test.sales,p,train.sales); results.append({'model':name,**score}); import joblib; joblib.dump(m,OUT/f'{name}.joblib')
        if hasattr(m,'feature_importances_'): pd.DataFrame({'feature':cols,'importance':m.feature_importances_}).sort_values('importance',ascending=False).to_csv(REP/f'{name}_feature_importance.csv',index=False)
        if name=='lightgbm_mae':
            try:
                import shap
                sample=Xt.sample(min(2000,len(Xt)),random_state=SEED)
                vals=shap.TreeExplainer(m).shap_values(sample)
                pd.DataFrame({'feature':cols,'mean_abs_shap':np.abs(vals).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False).to_csv(REP/'shap_summary.csv',index=False)
            except Exception as exc:
                (REP/'SHAP_NOT_RUN.txt').write_text(str(exc))
        if mlflow: mlflow.log_metrics(score); mlflow.log_artifact(str(OUT/f'{name}.joblib')); mlflow.end_run()
    from .analysis import rolling_validation, inventory_simulation, inventory_summary, event_test, make_eda
    from .quality import profile
    rolling_validation(df.dropna(subset=cols),cols).to_csv(REP/'rolling_validation.csv',index=False)
    sim=inventory_simulation(df); sim.to_csv(REP/'inventory_simulation.csv',index=False); inventory_summary(sim).to_csv(REP/'inventory_summary.csv',index=False)
    event_test(df).to_csv(REP/'event_test.csv',index=False)
    profile(df).to_csv(REP/'data_quality.csv',index=False)
    make_eda(df,REP/'figures')
    pd.DataFrame(results).to_csv(REP/'metrics.csv',index=False); (REP/'run_summary.json').write_text(json.dumps({'rows':len(df),'items':int(df.item_id.nunique()),'test_rows':len(test),'models':[x['model'] for x in results],'rolling_folds':3,'inventory_policy':'order-up-to with 7-day lead time and 95% service level'},indent=2))
    print(pd.DataFrame(results).to_string(index=False)); print(f'Wrote {REP}/metrics.csv')
if __name__=='__main__': run()
