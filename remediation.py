import os, json, uuid
from pathlib import Path
import pandas as pd
import joblib, mlflow
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from drift import TARGET

def retrain():
    # Synthetic drift labels are not evidence of real post-drift outcomes.
    path=Path('data/verified_labels.csv')
    if not path.exists(): return {'status':'blocked','reason':'Independent verified labeled data required'}
    meta=json.loads(Path('models/model_metadata.json').read_text())
    df=pd.read_csv(path); features=meta['features']
    if not df[TARGET].isin([0,1]).all() or df[TARGET].value_counts().min()<10 or df[TARGET].nunique()!=2: raise ValueError('Insufficient valid labels')
    train,test=train_test_split(df,test_size=.3,stratify=df[TARGET],random_state=73)
    champion=joblib.load('models/credit_risk_model.pkl'); candidate=clone(champion)
    candidate.fit(train[features],train[TARGET]); y=test[TARGET]
    old=roc_auc_score(y,champion.predict_proba(test[features])[:,1]); new=roc_auc_score(y,candidate.predict_proba(test[features])[:,1])
    version=str(uuid.uuid4()); dest=Path('models/candidates')/version; dest.mkdir(parents=True)
    joblib.dump(candidate,dest/'model.pkl')
    result={'status':'candidate_ready' if new>=old else 'candidate_rejected','champion_auc':old,'candidate_auc':new,'version':version,'promoted':False}
    (dest/'evaluation.json').write_text(json.dumps(result,indent=2))
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI','sqlite:///mlflow.db')); mlflow.set_experiment('Credit Risk Remediation')
    with mlflow.start_run(run_name=version):
        mlflow.log_metrics({'champion_auc':old,'candidate_auc':new}); mlflow.log_artifacts(str(dest))
    return result
