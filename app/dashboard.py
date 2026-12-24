from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed/ca1_foods_features.parquet'; MODEL=ROOT/'data/processed/lightgbm_tweedie.joblib'
FEATURES=['lag_1','lag_7','lag_14','lag_28','lag_56','roll_7','roll_28','wday','month','year','event','snap_CA','sell_price','price_missing']
st.set_page_config(page_title='CA_1 FOODS Demand Planner',page_icon='box',layout='wide')
st.markdown('<style>.stApp{background:linear-gradient(135deg,#061a35,#0b3d72,#0b6fa4);color:#f4f8ff}[data-testid="stSidebar"]{background:#082448}[data-testid="stMetric"]{background:#123f70;border:1px solid #4da3d9;padding:12px;border-radius:10px}h1,h2,h3,p,label{color:#f4f8ff!important}</style>',unsafe_allow_html=True)
if not DATA.exists() or not MODEL.exists(): st.error('Run python -m src.pipeline first.'); st.stop()
@st.cache_data
def load(): return pd.read_parquet(DATA)
@st.cache_resource
def get_model(): return joblib.load(MODEL)
df=load(); model=get_model(); st.title('CA_1 FOODS Demand & Inventory Planner'); st.caption('Interactive 28-day forecasting dashboard | Walmart M5 | Store CA_1')
with st.sidebar:
    st.header('Filters'); item=st.selectbox('Select item',sorted(df.item_id.unique())); dates=sorted(df.date.dt.date.unique()); selected=st.date_input('Historical date',value=dates[-1],min_value=dates[0],max_value=dates[-1]); window=st.slider('History window (days)',30,365,90)
x=df[df.item_id==item].sort_values('dnum'); row=x[x.date.dt.date==selected].tail(1); recent=x[x.date.dt.date<=selected].tail(window)
if row.empty: st.warning('No record for this date.'); st.stop()
usable=row.dropna(subset=FEATURES); pred=float(max(0,model.predict(usable[FEATURES])[0])) if not usable.empty else 0.0; sigma=float(x.sales.tail(28).std() or 0); forecast28=pred*28; p95=forecast28+1.645*sigma*np.sqrt(28); reorder=pred*7+1.645*sigma*np.sqrt(7)
c1,c2,c3,c4=st.columns(4); c1.metric('Selected date sales',f'{float(row.sales.iloc[0]):.1f} units'); c2.metric('Next-day forecast',f'{pred:.2f} units'); c3.metric('28-day forecast',f'{forecast28:.1f} units'); c4.metric('Reorder point',f'{reorder:.1f} units')
t1,t2,t3,t4=st.tabs(['Demand trend','Inventory decision','Explainability','Model & quality'])
with t1:
    st.subheader(f'Historical demand: {item}'); st.line_chart(recent.set_index('date')['sales']); st.subheader('Selected date record'); st.dataframe(row[['date','sales','sell_price','event','snap_CA']].T,use_container_width=True)
with t2:
    st.subheader('Demand uncertainty'); a,b,c=st.columns(3); a.metric('P50 demand / 28d',f'{forecast28:.1f}'); b.metric('P95 demand / 28d',f'{p95:.1f}'); c.metric('Safety stock',f'{max(0,p95-forecast28):.1f}')
    st.info('Reorder point assumes 7-day lead time and 95% service level. M5 has no current-stock feed, so this is a recommendation, not an automatic purchase order.')
    inv=ROOT/'reports/inventory_simulation.csv'
    if inv.exists(): st.dataframe(pd.read_csv(inv).query('item_id == @item'),use_container_width=True)
with t3:
    shap=ROOT/'reports/shap_summary.csv'
    if shap.exists(): st.bar_chart(pd.read_csv(shap).set_index('feature').head(10)); st.caption('Global SHAP importance for LightGBM MAE.')
    st.write('Selected-row feature values'); st.dataframe(row[FEATURES].T,use_container_width=True)
with t4:
    st.subheader('Model comparison'); st.dataframe(pd.read_csv(ROOT/'reports/metrics.csv'),use_container_width=True)
    quality=ROOT/'reports/data_quality.csv'
    if quality.exists(): st.subheader('Data quality'); st.dataframe(pd.read_csv(quality),use_container_width=True)
    st.write('Lower MAE, RMSSE and WAPE are better. Bias near zero is preferred. LightGBM Tweedie is the balanced business recommendation.')
