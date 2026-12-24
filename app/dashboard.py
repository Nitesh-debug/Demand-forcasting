import streamlit as st, pandas as pd, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='CA_1 FOODS forecast',layout='wide'); st.title('CA_1 FOODS demand & inventory')
metrics=ROOT/'reports/metrics.csv'; data=ROOT/'data/processed/ca1_foods_features.parquet'
if not metrics.exists() or not data.exists(): st.warning('Run `python -m src.pipeline` first.'); st.stop()
df=pd.read_parquet(data); metric_df=pd.read_csv(metrics); st.subheader('Model comparison'); st.dataframe(metric_df,use_container_width=True)
item=st.selectbox('Item',sorted(df.item_id.unique())); x=df[df.item_id==item].sort_values('dnum'); recent=x.tail(365); st.subheader('Historical demand'); st.line_chart(recent.set_index('date')['sales'])
latest=x.iloc[-1]; forecast=float(latest.roll_28*28); reorder=float(latest.roll_28*7+1.645*(x.sales.tail(28).std() or 0)*np.sqrt(7)); c1,c2,c3=st.columns(3); c1.metric('28-day forecast',f'{forecast:.1f} units'); c2.metric('Reorder point',f'{reorder:.1f} units'); c3.metric('Latest price',f'{latest.sell_price:.2f}')
inv=ROOT/'reports/inventory_simulation.csv'; shap=ROOT/'reports/shap_summary.csv'
if inv.exists():
    st.subheader('Inventory recommendation'); inv_item=pd.read_csv(inv).query('item_id == @item'); st.dataframe(inv_item,use_container_width=True)
    if not inv_item.empty: st.info(f"Suggested reorder point: {inv_item.iloc[0].reorder_point:.1f} units. P95 28-day demand: {inv_item.iloc[0].p95_28d:.1f} units.")
if shap.exists(): st.subheader('Global SHAP importance'); st.bar_chart(pd.read_csv(shap).set_index('feature').head(10))
model_path=ROOT/'data/processed/lightgbm_mae.joblib'
if model_path.exists():
    try:
        import shap, joblib
        features=['lag_1','lag_7','lag_14','lag_28','lag_56','roll_7','roll_28','wday','month','year','event','snap_CA','sell_price','price_missing']
        row=x.dropna(subset=features).tail(1)[features]
        vals=shap.TreeExplainer(joblib.load(model_path)).shap_values(row)[0]
        st.subheader('Selected-item SHAP explanation'); st.bar_chart(pd.DataFrame({'feature':features,'impact':vals}).set_index('feature').sort_values('impact'))
    except Exception as exc: st.info(f'Per-item SHAP unavailable: {exc}')
err=ROOT/'reports/metrics.csv'
if err.exists():
    x2=df[df.dnum.between(1914,1941)].copy(); x2['abs_naive_error']=(x2.sales-x2.lag_7).abs(); top=x2.groupby('item_id',as_index=False).agg(actual_units=('sales','sum'),naive_abs_error=('abs_naive_error','sum')).sort_values('naive_abs_error',ascending=False).head(20)
    st.subheader('Top item-level error segments'); st.dataframe(top,use_container_width=True)
st.subheader('Error analysis'); st.dataframe(metric_df.assign(abs_bias=metric_df.bias.abs()).sort_values('abs_bias',ascending=False),use_container_width=True)
quality=ROOT/'reports/data_quality.csv'
if quality.exists(): st.subheader('Data quality monitor'); st.dataframe(pd.read_csv(quality),use_container_width=True)
st.caption('Forecasting horizon: next 28 days. Planned price uses latest known price; reorder policy assumes 7-day lead time and 95% service level.')
