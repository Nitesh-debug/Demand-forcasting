"""Validation, EDA, and inventory utilities used by the project pipeline."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .pipeline import metrics

def event_test(df):
    """OLS event effect with weekday, month, year controls and residual autocorrelation."""
    from scipy.stats import t as t_dist
    x=df[['sales','event','wday','month','year']].dropna().copy()
    for c in ['wday','month','year']: x[c]=x[c].astype(str)
    X=pd.get_dummies(x[['event','wday','month','year']],drop_first=True,dtype=float); X.insert(0,'const',1.0)
    y=x.sales.to_numpy(float); a=X.to_numpy(float); beta=np.linalg.lstsq(a,y,rcond=None)[0]; resid=y-a@beta
    dof=max(len(y)-a.shape[1],1); s2=(resid@resid)/dof; cov=s2*np.linalg.pinv(a.T@a); se=np.sqrt(np.maximum(np.diag(cov),1e-12)); tval=beta[1]/se[1]; p=2*float(t_dist.sf(abs(tval),dof)); rho=float(np.corrcoef(resid[:-1],resid[1:])[0,1])
    return pd.DataFrame([{'term':'event','coefficient':beta[1],'std_error':se[1],'t_stat':tval,'p_value':p,'residual_lag1_autocorrelation':rho,'n':len(y)}])

def rolling_validation(df, cols, origins=(1802,1830,1858)):
    rows=[]
    for origin in origins:
        tr=df[df.dnum<origin]; va=df[(df.dnum>=origin)&(df.dnum<origin+28)]
        model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(tr[cols],tr.sales)
        p=np.maximum(0,model.predict(va[cols]))
        rows.append({'origin':origin,'model':'ridge',**metrics(va.sales,p,tr.sales)})
        rows.append({'origin':origin,'model':'seasonal_naive',**metrics(va.sales,va.lag_7,tr.sales)})
    return pd.DataFrame(rows)

def inventory_simulation(df, horizon=28, lead_time=7, service_level=.95, holding_cost=.10, stockout_cost=2.0):
    z=1.645; rows=[]
    for item,g in df.sort_values('dnum').groupby('item_id'):
        g=g[g.dnum>=1914].head(horizon)
        if g.empty: continue
        mean=float(g.roll_28.mean()); sigma=float(g.sales.std(ddof=0) or 0); demand=mean*lead_time
        target=demand+z*sigma*np.sqrt(lead_time); actual=float(g.sales.sum()); stockout=max(0,actual-target)
        rows.append({'item_id':item,'forecast_28d':mean*horizon,'p50_28d':mean*horizon,'p95_28d':mean*horizon+1.645*sigma*np.sqrt(horizon),'reorder_point':target,'actual_28d':actual,'stockout_units_baseline':stockout,'holding_cost':target*holding_cost,'stockout_cost':stockout*stockout_cost,'total_policy_cost':target*holding_cost+stockout*stockout_cost})
    return pd.DataFrame(rows)

def inventory_summary(sim):
    return pd.DataFrame([{'items':len(sim),'mean_forecast_28d':sim.forecast_28d.mean(),'mean_actual_28d':sim.actual_28d.mean(),'total_reorder_point':sim.reorder_point.sum(),'total_stockout_units_baseline':sim.stockout_units_baseline.sum()}])

def make_eda(df, out):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        (Path(out)/'EDA_NOT_RUN.txt').write_text(f'matplotlib unavailable: {exc}')
        return
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    daily=df.groupby('date',as_index=False).sales.sum(); fig,ax=plt.subplots(figsize=(10,4)); ax.plot(daily.date,daily.sales); ax.set(title='Business question: how does store demand trend?',ylabel='units'); fig.tight_layout(); fig.savefig(out/'demand_trend.png',dpi=140); plt.close(fig)
    wk=df.groupby('wday',as_index=False).sales.mean(); fig,ax=plt.subplots(figsize=(7,4)); ax.bar(wk.wday,wk.sales); ax.set(title='Business question: which weekday has higher demand?',xlabel='wday',ylabel='mean units'); fig.tight_layout(); fig.savefig(out/'weekday_effect.png',dpi=140); plt.close(fig)
    ev=df.groupby('event',as_index=False).sales.mean(); fig,ax=plt.subplots(figsize=(6,4)); ax.bar(ev.event.astype(str),ev.sales); ax.set(title='Business question: do event days change demand?',xlabel='event (0/1)',ylabel='mean units'); fig.tight_layout(); fig.savefig(out/'event_effect.png',dpi=140); plt.close(fig)
