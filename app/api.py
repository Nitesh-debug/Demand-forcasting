"""FastAPI model-serving layer for the CA_1 FOODS forecasting project."""
from pathlib import Path
from functools import lru_cache
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed/ca1_foods_features.parquet'
MODEL=ROOT/'data/processed/lightgbm_tweedie.joblib'
FEATURES=['lag_1','lag_7','lag_14','lag_28','lag_56','roll_7','roll_28','wday','month','year','event','snap_CA','sell_price','price_missing']
app=FastAPI(title='Retail Demand Forecast API',version='1.0.0',description='CA_1 FOODS 28-day demand and reorder recommendations')
class BatchRequest(BaseModel):
    item_ids:list[str]=Field(min_length=1,max_length=500)
@lru_cache(maxsize=1)
def artifacts():
    if not DATA.exists() or not MODEL.exists(): raise RuntimeError('Run python -m src.pipeline first')
    return pd.read_parquet(DATA),joblib.load(MODEL)
def forecast_one(item_id):
    try: df,model=artifacts()
    except RuntimeError as e: raise HTTPException(503,str(e))
    x=df[df.item_id==item_id].sort_values('dnum')
    if x.empty: raise HTTPException(404,f'Unknown item_id: {item_id}')
    row=x.dropna(subset=FEATURES).tail(1)
    if row.empty: raise HTTPException(422,'Insufficient history for item')
    pred=max(0,float(model.predict(row[FEATURES])[0])); sigma=float(x.sales.tail(28).std() or 0); reorder=pred*7+1.645*sigma*np.sqrt(7)
    return {'item_id':item_id,'forecast_next_day':float(round(pred,3)),'forecast_28d':float(round(pred*28,3)),'p95_28d':float(round(pred*28+1.645*sigma*np.sqrt(28),3)),'reorder_point_7d':float(round(reorder,3)),'latest_price':float(round(float(row.sell_price.iloc[0]),2)),'model':'lightgbm_tweedie'}
@app.get('/health')
def health(): return {'status':'ok','service':'retail-demand-forecast','model_exists':MODEL.exists(),'data_exists':DATA.exists()}
@app.get('/model-info')
def model_info(): return {'model':'lightgbm_tweedie','horizon_days':28,'store':'CA_1','category':'FOODS','features':FEATURES,'planned_price_assumption':'latest known price'}
@app.get('/forecast/{item_id}')
def forecast(item_id:str): return forecast_one(item_id)
@app.post('/batch-forecast')
def batch(req:BatchRequest): return {'forecasts':[forecast_one(i) for i in req.item_ids]}
