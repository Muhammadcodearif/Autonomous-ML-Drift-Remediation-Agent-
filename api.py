import os,json,uuid,sqlite3, threading
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, ConfigDict, create_model, Field
from sqlalchemy import create_engine,text
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from agent import build
from drift import drift_metrics

app=FastAPI(title='ML Drift Remediation Demo')
engine=create_engine(os.getenv('DATABASE_URL','sqlite:///audit.db'))
with engine.begin() as c: c.execute(text('CREATE TABLE IF NOT EXISTS audit (id VARCHAR(36) PRIMARY KEY, event VARCHAR(40), payload TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)'))
conn=sqlite3.connect('checkpoints.db',check_same_thread=False); graph=build(SqliteSaver(conn)); lock=threading.Lock()
features=['limit_bal','sex','education','marriage','age','pay_0','pay_2','pay_3','pay_4','pay_5','pay_6']+[f'bill_amt{i}' for i in range(1,7)]+[f'pay_amt{i}' for i in range(1,7)]
Record=create_model('Record',__config__=ConfigDict(extra='forbid',allow_inf_nan=False),**{f:(float,...) for f in features})
class Decision(BaseModel):
    approve:bool

def authorize(x_api_key:str=Header(default='')):
    key=os.getenv('ADMIN_API_KEY')
    if not key or x_api_key!=key: raise HTTPException(403,'Admin key required')

def audit(event,payload):
    with engine.begin() as c: c.execute(text('INSERT INTO audit(id,event,payload) VALUES (:id,:event,:payload)'),dict(id=str(uuid.uuid4()),event=event,payload=json.dumps(payload,default=str)))

def config(id): return {'configurable':{'thread_id':id}}

def status(id):
    s=graph.get_state(config(id)); return {'id':id,'state':s.values,'pending':bool(s.next)}

@app.get('/health')
def health(): return {'status':'ok'}

@app.post('/predict')
def predict(record:Record):
    if not Path('models/credit_risk_model.pkl').exists(): raise HTTPException(503,'Train model first')
    meta=json.loads(Path('models/model_metadata.json').read_text()); model=joblib.load('models/credit_risk_model.pkl')
    p=float(model.predict_proba(pd.DataFrame([record.model_dump()])[meta['features']])[0,1]); result={'probability':p,'prediction':int(p>=meta['threshold']),'model':meta['selected_model'],'educational_only':True}; audit('prediction',result); return result

@app.get('/drift',dependencies=[Depends(authorize)])
def drift(): return drift_metrics.invoke({})

@app.post('/runs',dependencies=[Depends(authorize)])
def start():
    id=str(uuid.uuid4())
    with lock: graph.invoke({},config(id)); result=status(id); audit('run_started',result)
    return result

@app.get('/runs/{id}',dependencies=[Depends(authorize)])
def get_run(id:str): return status(id)

@app.post('/runs/{id}/decision',dependencies=[Depends(authorize)])
def decide(id:str,decision:Decision):
    with lock:
        if not status(id)['pending']: raise HTTPException(409,'No pending approval')
        audit('human_decision',{'id':id,'approve':decision.approve}); graph.invoke(Command(resume=decision.approve),config(id)); result=status(id); audit('run_completed',result)
    return result

@app.get('/audit',dependencies=[Depends(authorize)])
def history():
    with engine.connect() as c: return [dict(r) for r in c.execute(text('SELECT * FROM audit ORDER BY created_at DESC LIMIT 100')).mappings()]
