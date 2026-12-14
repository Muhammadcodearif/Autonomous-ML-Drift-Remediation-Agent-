import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.spatial.distance import jensenshannon
from langchain_core.tools import tool
from feature_engineering import create_features
TARGET='default_payment_next_month'

def distributions(a,b,categorical=False):
    if categorical:
        a=a.astype('string').fillna('__missing__'); b=b.astype('string').fillna('__missing__')
        keys=sorted(set(a)|set(b)); return a.value_counts().reindex(keys,fill_value=0).to_numpy(),b.value_counts().reindex(keys,fill_value=0).to_numpy()
    edges=np.unique(a.dropna().quantile(np.linspace(0,1,11)).to_numpy())
    inner=edges[1:-1] if len(edges)>1 else edges
    bins=np.r_[-np.inf,inner,np.inf]
    return tuple(np.r_[np.histogram(x.dropna(),bins)[0],x.isna().sum()] for x in (a,b))

def calculate(reference,production):
    a=create_features(reference.drop(columns=[TARGET],errors='ignore')); b=create_features(production.drop(columns=[TARGET],errors='ignore'))
    rows=[]
    for col in a:
        x,y=distributions(a[col],b[col],col in ['sex','education','marriage'] or col.startswith('pay_') and not col.startswith('pay_amt'))
        p=(x+0.5)/(x.sum()+0.5*len(x)); q=(y+0.5)/(y.sum()+0.5*len(y))
        mask=x+y>0
        table=np.array([x[mask],y[mask]])
        chi,pval=chi2_contingency(table,correction=False)[:2] if table.shape[1]>1 else (0.,1.)
        psi=float(np.sum((q-p)*np.log(q/p)))
        rows.append(dict(feature=col,psi=psi,js=float(jensenshannon(p,q,base=2)**2),chi_square=float(chi),p_value=float(pval),severity='high' if psi>=.25 else 'moderate' if psi>=.1 else 'low'))
    return sorted(rows,key=lambda r:r['psi'],reverse=True)

@tool
def drift_metrics() -> list[dict]:
    """Calculate feature drift on the reference and simulated production datasets."""
    return calculate(pd.read_csv('data/reference.csv'),pd.read_csv('data/production.csv'))
