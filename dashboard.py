import os
import requests,pandas as pd,streamlit as st
from dotenv import load_dotenv
load_dotenv(); st.set_page_config(page_title='Drift Ops',layout='wide'); st.title('ML Drift & Remediation')
base=os.getenv('API_URL','http://localhost:8000'); key=st.sidebar.text_input('Admin API key',type='password'); headers={'X-API-Key':key}
def call(method,path,**kwargs):
    try:
        r=requests.request(method,base+path,headers=headers,timeout=300,**kwargs); r.raise_for_status(); return r.json()
    except requests.RequestException as e: st.error(str(e)); return None
if st.button('Scan drift'):
    rows=call('GET','/drift'); st.session_state['metrics']=rows
if st.session_state.get('metrics'):
    df=pd.DataFrame(st.session_state.metrics); st.bar_chart(df.set_index('feature')['psi']); st.dataframe(df)
if st.button('Start agent investigation'):
    st.session_state['run']=call('POST','/runs')
run=st.session_state.get('run')
if run:
    st.json(run['state'].get('brief',{})); st.write('Run ID:',run['id'])
    if run['pending']:
        a,b=st.columns(2)
        for col,label,decision in [(a,'Approve retraining',True),(b,'Reject',False)]:
            if col.button(label):
                result=call('POST',f"/runs/{run['id']}/decision",json={'approve':decision})
                if result: st.session_state['run']=result; st.rerun()
    else: st.json(run['state'].get('result',{}))
if st.button('Load audit history'): st.dataframe(call('GET','/audit'))
