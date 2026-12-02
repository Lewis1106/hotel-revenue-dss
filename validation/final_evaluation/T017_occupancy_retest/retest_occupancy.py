import sqlite3, json, csv, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
root=Path(__file__).resolve().parents[3]; out=Path(__file__).resolve().parent;out.mkdir(exist_ok=True)
with sqlite3.connect(root/'data/final/hotel_dss.db') as con:
 daily=pd.read_sql_query('SELECT * FROM fact_daily_stay',con)
 dd=pd.read_sql_query('SELECT * FROM dim_date',con)
occ=daily.merge(dd,left_on='stay_date_id',right_on='date_id',how='left')
occ['occupancy_rate']=occ.occupied_rooms/occ.capacity_rooms
occ=occ.sort_values('stay_date_id').reset_index(drop=True)
a=int(len(occ)*.6);b=int(len(occ)*.8)
train,val,test=occ.iloc[:a],occ.iloc[a:b],occ.iloc[b:]
# Refit the exact KPI2 selected configuration from evaluate_models.py, independently of pickle incompatibility.
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
num2=["month","week_number","day_of_month","is_weekend","year"]
cat2=["hotel_id","season"]
feat=num2+cat2
num2b=num2+["month_sin","month_cos"]
featb=num2b+cat2
def add_cyc(d):
 d=d.copy(); d["month_sin"]=np.sin(2*np.pi*d.month/12); d["month_cos"]=np.cos(2*np.pi*d.month/12);return d
def pre(n,c):return ColumnTransformer([("num",SimpleImputer(strategy="median"),n),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),c)])
orig=Pipeline([("preprocessor",pre(num2,cat2)),("estimator",GradientBoostingRegressor(n_estimators=300,max_depth=3,learning_rate=.05,random_state=42))]);orig.fit(train[feat],train.occupancy_rate)
imp=Pipeline([("preprocessor",pre(num2b,cat2)),("estimator",GradientBoostingRegressor(n_estimators=400,max_depth=3,learning_rate=.05,random_state=42))]);imp.fit(add_cyc(train[feat]),train.occupancy_rate)
keep=r2_score(val.occupancy_rate,imp.predict(add_cyc(val[feat])))>=r2_score(val.occupancy_rate,orig.predict(val[feat]))
trv=pd.concat([train,val]);model=Pipeline([("preprocessor",pre(num2b if keep else num2,cat2)),("estimator",GradientBoostingRegressor(n_estimators=400 if keep else 300,max_depth=3,learning_rate=.05,random_state=42))]);model.fit(add_cyc(trv[feat]) if keep else trv[feat],trv.occupancy_rate)
yp=model.predict(add_cyc(test[feat]) if keep else test[feat])
res=test[['hotel_id','stay_date_id','full_date','season','month','occupied_rooms','capacity_rooms','occupancy_rate']].copy()
res['prediction']=yp
res['absolute_error_pp']=(res.occupancy_rate-res.prediction).abs()*100
res['excluded_truncated_end']=res.stay_date_id>=20170901
# baseline from original evaluate_models.py
mean=float(pd.concat([train,val]).occupancy_rate.mean()); month_means=train.groupby('month').occupancy_rate.mean()
res['constant_baseline']=mean
res['monthly_baseline']=res.month.map(month_means).fillna(mean)
def scores(frame, col):
 return {'n':len(frame),'MAE_pp':float(mean_absolute_error(frame.occupancy_rate,frame[col])*100),'RMSE_pp':float(np.sqrt(mean_squared_error(frame.occupancy_rate,frame[col]))*100),'R2':float(r2_score(frame.occupancy_rate,frame[col]))}
sub=res[~res.excluded_truncated_end]; end=res[res.excluded_truncated_end]
report={'source':'Hotel_DSS_Merged/evaluate_models.py; occupancy_model.pkl; hotel_dss.db', 'method':'Reproduction of evaluate_models.py original 60/20/20 row-wise chronological split; refit selected configuration once on original train+validation (needed due sklearn pickle incompatibility); subset test without Sep 2017; same predictions used for all comparisons', 'split':{'train':len(train),'validation':len(val),'test':len(test),'first_test_date':test.full_date.min(),'last_test_date':test.full_date.max()},'original_test':{'DSS':scores(res,'prediction'),'Constant':scores(res,'constant_baseline'),'Monthly':scores(res,'monthly_baseline')},'restricted_test':{'DSS':scores(sub,'prediction'),'Constant':scores(sub,'constant_baseline'),'Monthly':scores(sub,'monthly_baseline')},'model_selection_improved':bool(keep),'excluded_rows':len(end),'excluded_dates':sorted(end.full_date.unique().tolist()),'excluded_dss':scores(end,'prediction') if len(end)>1 else None,'notes':['Exclusion is post-hoc diagnostic; do not reclassify original failed stability criterion as Pass.','Original evaluation target is occupied_rooms/capacity_rooms (not capped at 1.0).','Recreated sklearn model from evaluate_models.py; saved model could not be reliably loaded under different sklearn version.','This is not a new independently held-out test.']}
res.to_csv(out/'T017_Occupancy_Test_Predictions.csv',index=False)
with open(out/'T017_Occupancy_Retest_Results.json','w') as f:json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
