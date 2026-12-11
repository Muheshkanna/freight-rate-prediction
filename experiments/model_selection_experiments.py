import sys; sys.path.insert(0,'src')
import pandas as pd, numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from freight.config import load_config
from freight.data import *
from freight.cleaning import *
from freight.features import *
from freight.splits import *
from freight.models import *
from freight.evaluate import metrics
cfg=load_config(); tr=load_train(cfg); va=load_validation(cfg)
ref=fit_reference([tr.drop(columns='posted_rate'),va],cfg,tr)
trc=clean(tr,ref,cfg); X=build_features(trc,ref); y=trc.posted_rate.values
class Lin:
    def __init__(s,name,feats,kind='ridge',target='rate'): s.name,s.f,s.k,s.t=name,feats,kind,target
    def design(s,X):
        Z=X[s.f].copy()
        for k in (1,2): Z[f'eq{k}']=(X.equipment_code==k).astype(float)
        Z=Z.drop(columns=['equipment_code'],errors='ignore'); Z['ld2']=X.log_distance**2
        Z['ld_eq1']=X.log_distance*(X.equipment_code==1); Z['ld_eq2']=X.log_distance*(X.equipment_code==2)
        return (Z-s.mu)/s.sd if hasattr(s,'mu') else Z
    def fit(s,X,df,y):
        Z=s.design(X); s.mu,s.sd=Z.mean(),Z.std().replace(0,1)
        Zs=(Z-s.mu)/s.sd
        yt=np.log(y) if s.t=='rate' else np.log(y/X.distance)
        s.m=(HuberRegressor(epsilon=1.35,alpha=1e-3,max_iter=500) if s.k=='huber' else Ridge(1.0)).fit(Zs,yt); return s
    def predict(s,X,df):
        p=np.exp(s.m.predict((s.design(X))))
        return p if s.t=='rate' else p*X.distance.values
P=dict(cfg['lgbm']); rows=[]
def run(name,mk):
    for st,a,b in expanding_window_folds(trc,cfg['cv']['folds']):
        m=mk().fit(X.iloc[a],trc.iloc[a],y[a]); p=m.predict(X.iloc[b],trc.iloc[b]); r=metrics(y[b],p); r.update(model=name,fold=st); rows.append(r)
B=FEATURE_SETS['base']; BM=B+['market_index','mi_7d']
for nm,f in [('base',B),('base+mi',BM),('base+mi+qs',BM+['quote_signal']),('base+mi+cal',BM+['dow','days_to_holiday'])]:
    run(f'ridge_lr|{nm}',lambda f=f:Lin('r',f,'ridge'))
    run(f'huber_lr|{nm}',lambda f=f:Lin('h',f,'huber'))
    run(f'huber_rpm|{nm}',lambda f=f:Lin('h',f,'huber','rpm'))
P2=dict(P,n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=100)
for obj in ['huber','l1']:
    for nm,f in [('base',B),('base+mi',BM)]:
        run(f'lgbm_{obj}|{nm}',lambda f=f,obj=obj:GBMRate(f,P2,42,'log_rate',obj))
r=pd.DataFrame(rows); print(r.groupby('model')[['MAE','RMSE','MAPE_%','MedAPE_%','R2']].mean().round(3).sort_values('MAE'))
