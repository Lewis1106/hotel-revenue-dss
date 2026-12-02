"""Reproducible leakage-conscious 30-day-ahead occupancy model comparison."""
from pathlib import Path
import json,sqlite3
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent;OUT.mkdir(exist_ok=True)
with sqlite3.connect(ROOT/'data/final/hotel_dss.db') as con:
 daily=pd.read_sql('select * from fact_daily_stay',con)
 dates=pd.read_sql('select * from dim_date',con)
 bookings=pd.read_sql('select booking_id,hotel_id,booking_date_id,arrival_date_id,status_date_id,is_canceled,total_nights,reservation_status from fact_booking',con)
occ=daily.merge(dates,left_on='stay_date_id',right_on='date_id').query('stay_date_id < 20170901').copy()
occ['stay_date']=pd.to_datetime(occ.full_date);occ['occupancy_rate']=np.minimum(occ.occupied_rooms,occ.capacity_rooms)/occ.capacity_rooms
bookings['booking_date']=pd.to_datetime(bookings.booking_date_id.astype(str),format='%Y%m%d')
bookings['arrival_date']=pd.to_datetime(bookings.arrival_date_id.astype(str),format='%Y%m%d')
bookings['status_date']=pd.to_datetime(bookings.status_date_id.astype(str),format='%Y%m%d')
# Expand stays to hotel-night to account for multi-night bookings; no arrival-day-only proxy.
b=bookings.loc[bookings.total_nights.between(1,45)].copy()
expanded=b.loc[b.index.repeat(b.total_nights)].copy()
expanded['night_offset']=expanded.groupby(level=0).cumcount().to_numpy()
expanded['stay_date']=expanded['arrival_date']+pd.to_timedelta(expanded.night_offset,unit='D')
expanded=expanded[expanded.stay_date.between(occ.stay_date.min(),occ.stay_date.max())].copy()
for h in [30,14,7]:
 asof=expanded.stay_date-pd.Timedelta(days=h)
 # Booking not made yet, or cancellation already occurred, cannot be on books.
 active=(expanded.booking_date<=asof)&(~((expanded.is_canceled==1)&(expanded.status_date<=asof)))
 counts=expanded.loc[active].groupby(['hotel_id','stay_date']).booking_id.nunique()
 name=f'on_books_{h}d';occ[name]=occ.set_index(['hotel_id','stay_date']).index.map(counts).astype(float)
 occ[name]=occ[name].fillna(0)
 occ[f'pace_{h}d_pct']=occ[name]/occ.capacity_rooms*100
occ['month_sin']=np.sin(2*np.pi*occ.month/12);occ['month_cos']=np.cos(2*np.pi*occ.month/12)
unique_dates=np.sort(occ.stay_date_id.unique());a=int(.6*len(unique_dates));bb=int(.8*len(unique_dates))
tr=occ[occ.stay_date_id.isin(unique_dates[:a])];va=occ[occ.stay_date_id.isin(unique_dates[a:bb])];te=occ[occ.stay_date_id.isin(unique_dates[bb:])]
# Strict training labels available before the next split's forecast-origin date.
tr_fit=tr[tr.stay_date <=va.stay_date.min()-pd.Timedelta(days=30)]
trv=pd.concat([tr,va]);trv_fit=trv[trv.stay_date <=te.stay_date.min()-pd.Timedelta(days=30)]
base_num=['month','week_number','day_of_month','is_weekend','year','month_sin','month_cos'];cat=['hotel_id','season']
def mod(extra):
 n=base_num+extra
 pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),n),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
 return Pipeline([('pre',pre),('gb',GradientBoostingRegressor(n_estimators=400,max_depth=3,learning_rate=.05,random_state=42))])
def score(y,p):return {'n':int(len(y)),'MAE_pp':float(mean_absolute_error(y,p)*100),'RMSE_pp':float(np.sqrt(mean_squared_error(y,p))*100),'R2':float(r2_score(y,p))}
# Choose among calendar and booking-pace only using validation, then refit and one holdout test.
cands={'calendar_only':[],'pace_30d':['pace_30d_pct'],'pace_30d_14d':['pace_30d_pct','pace_14d_pct'],'pace_30d_14d_7d':['pace_30d_pct','pace_14d_pct','pace_7d_pct']}
# Strict 30d decision horizon: 14d and 7d data are future info and are diagnostics only (NOT eligible in selection).
valid_names=['calendar_only','pace_30d']
validation={};test={};predcols={};models={}
for nm in valid_names:
 m=mod(cands[nm]);m.fit(tr_fit, tr_fit.occupancy_rate);pv=np.clip(m.predict(va),0,1)
 validation[nm]=score(va.occupancy_rate,pv)
 m2=mod(cands[nm]);m2.fit(trv_fit,trv_fit.occupancy_rate);pt=np.clip(m2.predict(te),0,1)
 test[nm]=score(te.occupancy_rate,pt);predcols[nm]=pt
selected=min(valid_names,key=lambda n:validation[n]['MAE_pp'])
base=trv_fit.groupby(['hotel_id','month']).occupancy_rate.mean();fallback=trv_fit.occupancy_rate.mean()
monthly=np.array([base.get((r.hotel_id,r.month),fallback) for r in te.itertuples()]);test['hotel_month_mean']=score(te.occupancy_rate,monthly)
out=te[['hotel_id','stay_date_id','full_date','occupied_rooms','capacity_rooms','occupancy_rate','on_books_30d','on_books_14d','on_books_7d','pace_30d_pct']].copy();out['prediction_calendar_only']=predcols['calendar_only'];out['prediction_pace_30d']=predcols['pace_30d'];out['prediction_monthly_baseline']=monthly;out['selected_model_prediction']=predcols[selected];out.to_csv(OUT/'T019_Booking_Pace_Test_Predictions.csv',index=False)
report={'test_type':'Reconstructed reservation history, point-in-time 30-day-before-stay; holdout chronological evaluation', 'data':{'hotel_nights':int(len(occ)),'expanded_booking_nights':int(len(expanded)),'bookings':len(bookings),'first_date':str(occ.stay_date.min().date()),'last_date':str(occ.stay_date.max().date()),'reconstruction':'On-books on stay_date -30d = reservations booked by that date and not cancelled by that date, spread across each night of the stay. Terminal booking status is used only to infer cancellation cutoff.'},'split':{x:{'rows':len(d),'from':str(d.stay_date.min().date()),'to':str(d.stay_date.max().date())} for x,d in [('train_full',tr),('train_asof_eligible',tr_fit),('validation',va),('train_validation_asof_eligible',trv_fit),('test',te)]},'validation':validation,'test':test,'validation_selected':selected,'selected_val_test_R2_gap':abs(validation[selected]['R2']-test[selected]['R2']),'passes_R2_gap_015':abs(validation[selected]['R2']-test[selected]['R2'])<=.15,'notes':['7d and 14d counts are diagnostic only and NOT used in 30-day-ahead prediction','Reconstructed as-of views are retrospective: exact change history and no-show events not independently timestamped','Full calendar-only model is retrained with 30-day label availability embargo; do not compare to earlier T018 as if identical training protocol','Single held-out Test after validation-based selection; evaluation of multiple model diagnostics on test does not authorize choosing winner by test','The original dataset and deployed models are not modified','Coverage limited to represented bookings; source data may not contain all modifications and no-shows']}
(OUT/'T019_Booking_Pace_Evaluation.json').write_text(json.dumps(report,indent=2))
(OUT/'README.md').write_text('# T019 Booking Pace Occupancy Evaluation\n\n`python booking_pace_formal.py`\n\n30-day-ahead prediction of hotel-night physical occupancy. All stay-night counts from each booking are expanded, not just arrivals. The on-books feature uses only booking dates and cancellation dates at or before `stay_date - 30 days`; final outcome excluded. Same chronological train/validation/test dates as T018, plus 30-day label-availability embargo. Compare calendar-only and booking-pace model with identical data and training restrictions. 14d and 7d counts included for diagnostics only, never in the 30d predictor. See JSON for metrics and assumptions. Reconstructed histories are *not* independently observed real-time snapshots. Existing model and database untouched.\n')
print(json.dumps(report,indent=2))
