"""Standalone, reproducible occupancy chronological evaluation; does not modify application or model files."""
import sqlite3,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent;OUT.mkdir(exist_ok=True)
with sqlite3.connect(ROOT/'data/final/hotel_dss.db') as con:
 daily=pd.read_sql_query('select * from fact_daily_stay',con)
 dates=pd.read_sql_query('select * from dim_date',con)
occ=daily.merge(dates,left_on='stay_date_id',right_on='date_id',how='left')
occ['occupancy_rate']=np.minimum(occ.occupied_rooms,occ.capacity_rooms)/occ.capacity_rooms
occ['raw_demand_rate']=occ.occupied_rooms/occ.capacity_rooms
allrows=len(occ); excluded=occ[occ.stay_date_id>=20170901].copy()
occ=occ[occ.stay_date_id<20170901].copy()
# Split by unique date, not row, to prevent same-day leakage between hotels.
unique_dates=np.sort(occ.stay_date_id.unique());a=int(.6*len(unique_dates));b=int(.8*len(unique_dates))
tr=occ[occ.stay_date_id.isin(unique_dates[:a])].copy();va=occ[occ.stay_date_id.isin(unique_dates[a:b])].copy();te=occ[occ.stay_date_id.isin(unique_dates[b:])].copy()
num=['month','week_number','day_of_month','is_weekend','year'];cat=['hotel_id','season'];feat=num+cat
nums=num+['month_sin','month_cos'];feats=nums+cat
def cyc(x):
 x=x.copy();x['month_sin']=np.sin(2*np.pi*x.month/12);x['month_cos']=np.cos(2*np.pi*x.month/12);return x
def make_model(improved=False):
 n=nums if improved else num
 pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),n),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
 est=GradientBoostingRegressor(n_estimators=400 if improved else 300,max_depth=3,learning_rate=.05,random_state=42)
 return Pipeline([('preprocessor',pre),('estimator',est)])
def score(y,p):return dict(n=int(len(y)),MAE_pp=float(mean_absolute_error(y,p)*100),RMSE_pp=float(np.sqrt(mean_squared_error(y,p))*100),R2=float(r2_score(y,p)))
candidates={}; models={}
for improved in (False,True):
 name='cyclical_400' if improved else 'original_300'; m=make_model(improved); m.fit(cyc(tr[feat]) if improved else tr[feat],tr.occupancy_rate);pred=m.predict(cyc(va[feat]) if improved else va[feat]);candidates[name]=score(va.occupancy_rate,pred);models[name]=m
selected=max(candidates,key=lambda name:candidates[name]['R2']);improved=selected=='cyclical_400'
trv=pd.concat([tr,va]);final=make_model(improved);final.fit(cyc(trv[feat]) if improved else trv[feat],trv.occupancy_rate)
pred=final.predict(cyc(te[feat]) if improved else te[feat]);pred_clipped=np.clip(pred,0,1)
# Baselines computed exclusively on training history (training+validation before test).
mean=trv.occupancy_rate.mean();monthmeans=trv.groupby('month').occupancy_rate.mean();hotelmeans=trv.groupby('hotel_id').occupancy_rate.mean()
base_constant=np.full(len(te),mean);base_month=te.month.map(monthmeans).fillna(mean).values;base_hotel=te.hotel_id.map(hotelmeans).fillna(mean).values
out=te[['hotel_id','stay_date_id','full_date','month','season','occupied_rooms','capacity_rooms','occupancy_rate','raw_demand_rate']].copy();out['predicted_rate']=pred;out['predicted_rate_clipped']=pred_clipped;out['constant_baseline']=base_constant;out['monthly_baseline']=base_month;out['hotel_baseline']=base_hotel;out['abs_error_pp']=np.abs(out.occupancy_rate-pred)*100;out.to_csv(OUT/'T018_Formal_Test_Predictions.csv',index=False)
report={
 'purpose':'Formal chronological occupancy evaluation with pre-declared exclusion of incomplete post-Aug-2017 boundary, unique-date split, model selection on validation only, test once',
 'data':{'total_original_rows':allrows,'excluded_post_20170831_rows':len(excluded),'retained_rows':len(occ),'unique_retained_dates':len(unique_dates),'removed_dates':sorted(excluded.full_date.unique().tolist()),'target':'min(occupied_rooms,capacity_rooms)/capacity_rooms; unlike legacy evaluate_models.py, physical occupancy capped at 100%'},
 'split':{k:{'rows':len(x),'unique_dates':int(x.stay_date_id.nunique()),'first_date':str(x.full_date.min()),'last_date':str(x.full_date.max())} for k,x in [('train',tr),('validation',va),('test',te)]},
 'validation_candidate_scores':candidates,'selected_model':selected,
 'test_scores':{'DSS_unclipped':score(te.occupancy_rate,pred),'DSS_clipped':score(te.occupancy_rate,pred_clipped),'constant':score(te.occupancy_rate,base_constant),'monthly':score(te.occupancy_rate,base_month),'hotel_mean':score(te.occupancy_rate,base_hotel)},
 'stability':{'selected_validation_R2':candidates[selected]['R2'],'test_R2':score(te.occupancy_rate,pred)['R2'],'absolute_R2_gap':abs(candidates[selected]['R2']-score(te.occupancy_rate,pred)['R2']),'passes_prior_0_15_gap_threshold':abs(candidates[selected]['R2']-score(te.occupancy_rate,pred)['R2'])<=.15},
 'caveats':['Not directly comparable to legacy test: removes truncated tail before split, uses a unique-date split, caps occupied rooms at hotel capacity.','Boundary exclusion is motivated by source period; not a definitive proof that all September nights are incomplete.','Model selection performed on validation; one held-out test.','This model uses calendar predictors, not booking pace or live forecast inputs.','No official deployed model or database modified.']}
(OUT/'T018_Formal_Evaluation.json').write_text(json.dumps(report,indent=2))
(OUT/'README.md').write_text('# T018 Formal Occupancy Chronological Evaluation\n\nRun `python formal_occupancy_evaluation.py` from anywhere; it reads `data/final/hotel_dss.db` from the repository root.\n\nUses the original SQL data and sklearn GradientBoosting configurations. Filters all hotel-night rows on or after 2017-09-01 *before* partitioning; partitions 60/20/20 by unique dates, selects model on validation R², retrains on train+validation and tests once. Uses physically capped occupancy. Compare models only within this new evaluation, not numerically against the old R² as if identical datasets/targets.\n\nTest evidence: CSV has all holdout predictions, JSON stores split boundaries and metrics. The original REQ-02-T03 failure remains a historical result.\n')
print(json.dumps(report,indent=2))
