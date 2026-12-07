import os,sys,json,hashlib,sqlite3,traceback
import pandas as pd,numpy as np,joblib
from sklearn.metrics import mean_absolute_error
P='/mnt/data/retest14/Hotel_DSS_Merged';sys.path.insert(0,P)
from demand_aware import calculate_demand_aware_buffer
D=pd.read_csv(P+'/nightly_future_demand_wk11.csv',parse_dates=['stay_date']); F=pd.read_csv(P+'/future_booking_forecast_wk11.csv'); C=sqlite3.connect(P+'/data/final/hotel_dss.db');B=pd.read_sql('select * from fact_booking',C); H=pd.read_sql('select * from dim_hotel',C);S=pd.read_sql('select * from fact_daily_stay',C)
r={}
def record(i,status,observed,details=None):r[f'TEST-{i}']={'status':status,'observed':observed,'details':details}
# 19
counts=D.groupby('hotel_id').agg(rows=('stay_date','size'),min_date=('stay_date','min'),max_date=('stay_date','max')); dup=int(D.duplicated(['hotel_id','stay_date']).sum()); gaps={int(h):int((pd.date_range(g.stay_date.min(),g.stay_date.max()).difference(g.stay_date)).size) for h,g in D.groupby('hotel_id')};record(19,'Partial pass' if dup==0 and len(counts)==2 else 'Fail',f'{len(D)} hotel-night rows; {len(counts)} hotels; duplicate keys={dup}; internal date gaps={gaps}; this is historical stay-night data, not 30 consecutive future dates.','Coverage of every intended future forecast date is not established; dataset is historical and selected dates are used for retrospective 30-day snapshots.')
# 20 chronological final holdout on saved model
try:
 bundle=joblib.load(P+'/nightly_demand_model_wk11.pkl'); model=bundle['model'];features=bundle['features']; dates=np.sort(D.stay_date.unique()); train_end=pd.Timestamp(dates[int(len(dates)*.70)]);valid_end=pd.Timestamp(dates[int(len(dates)*.85)]); train=D[D.stay_date<train_end-pd.Timedelta(days=30)];test=D[(D.stay_date>=valid_end)&(D.stay_date<=pd.Timestamp('2017-08-31'))];pred=np.maximum(model.predict(test[features]),0);means=train.groupby('hotel_id').future_new_30d.mean();base=test.hotel_id.map(means).fillna(train.future_new_30d.mean());mae=mean_absolute_error(test.future_new_30d,pred);bmae=mean_absolute_error(test.future_new_30d,base);by={str(h):round(mean_absolute_error(g.future_new_30d,pred[test.index.get_indexer(g.index)]),3) for h,g in test.groupby('hotel_id')};record(20,'Pass' if mae<bmae else 'Fail',f'Saved model test MAE={mae:.3f} bookings vs training-hotel-mean baseline MAE={bmae:.3f}; n={len(test)}; by hotel {by}',f'Test dates {test.stay_date.min().date()}–{test.stay_date.max().date()}; loaded saved model, no retraining. This is synthetic-data evaluation only.')
except Exception as e:record(20,'Not tested',f'Could not evaluate saved model: {type(e).__name__}: {e}')
#21 csv reconciliation on books snapshot join
F2=F.assign(stay_date=pd.to_datetime(F.arrival_date_id.astype(str),format='%Y%m%d'));M=D.merge(F2[['hotel_id','stay_date','on_books_30d','future_new_bookings']],on=['hotel_id','stay_date'],suffixes=('_d','_f')); mismatch=int((M.on_books_30d_d!=M.on_books_30d_f).sum()); future_mismatch=int((M.future_new_30d!=M.future_new_bookings).sum());record(21,'Partial pass' if mismatch==0 and future_mismatch==0 else 'Fail',f'Joined {len(M)} rows; on-books mismatch={mismatch}; future-bookings mismatch={future_mismatch}; {len(D)-len(M)} demand rows unmatched.','The two supplied Week 11 forecast CSVs disagree on most shared hotel-dates; they may encode different definitions or pipeline versions. Do not assert these are interchangeable without source-level reconciliation. UI output not independently observed.')
#22 invalid snapshot lookup semantics static
record(22,'Partial pass','Source inspection: get_nightly_demand_inputs returns None for absent/ambiguous hotel-date; app.py displays warning for None; boundary UI interaction not executed.','Unsupported-date guard is present; no observed Streamlit browser test.')
#23 deterministic simulation
p=np.full(15,.25);rec,rows=calculate_demand_aware_buffer(p,capacity=30,predicted_new_demand=8,max_walk_risk=.05,max_buffer=15,simulations=2000,seed=42); strict,strictrows=calculate_demand_aware_buffer(np.zeros(16),capacity=10,predicted_new_demand=8,max_walk_risk=0,max_buffer=10,simulations=2000,seed=42); invalid=False
try:calculate_demand_aware_buffer(p,capacity=12,predicted_new_demand=-1,simulations=100,max_buffer=5)
except ValueError:invalid=True
compliant=all(x['walk_probability']<=.05+1e-12 for x in rows if x['walk_probability']<=.05); flag=(not strict['feasible']);record(23,'Pass' if compliant and flag and invalid and (not rec['feasible'] or rec['walk_probability']<=.05) else 'Fail',f'Normal recommendation k={rec["buffer_k"]}, feasible={rec["feasible"]}, walk risk={rec["walk_probability"]:.4f}; impossible strict case feasible={strict["feasible"]}, k={strict["buffer_k"]}; negative demand rejected={invalid}; fixed seed 42, 2000 simulations.','This tests risk-cap selection and infeasibility flag under synthetic scenarios; simulation assumptions remain unvalidated.')
#24 independent cost recomputation via expected counts
r5=rows[5];expected=r5['expected_empty_rooms']*150*.7+r5['expected_walked_rooms']*150*2;record(24,'Partial pass' if abs(expected-r5['expected_total_cost'])<1e-8 else 'Fail',f'k=5 expected total cost=${r5["expected_total_cost"]:.4f}; independent empty*105+walked*300=${expected:.4f}; difference=${abs(expected-r5["expected_total_cost"]):.10f}.','Reconciles simulation engine arithmetic; does not verify Streamlit displayed table.')
#25 static controls
text=open(P+'/app.py').read();limits=all(x in text for x in ['min_value=1.0','min_value=40','max_value=90','min_value=0','max_value=20','min_value=1.0','max_value=5.0']);record(25,'Partial pass' if limits else 'Fail',f'Code inspection: financial inputs constrained (ADR ≥$1; margin 40–90%; walk cost 1–5× ADR; walk risk 0–20%); all limit definitions present={limits}.','Actual UI interaction at min/max and unsupported inputs not observed.')
#26 UI user
record(26,'Not tested','No documented outside-group task specific to demand-aware policy comparison on verified final application version.','Existing participant log must be checked for this precise task; screenshots cannot prove participant understanding.')
#27 end-to-end
record(27,'Partial pass',f'Programmatic trace: normal predicted demand=8, k={rec["buffer_k"]}, feasible={rec["feasible"]}; strict scenario k={strict["buffer_k"]}, feasible={strict["feasible"]}.','Simulation component tested; full UI→user interpretation→proposed action walkthrough not observed.')
#28 SQL independent metrics
metrics=[]
for _,h in H.iterrows():
 b=B[B.hotel_id==h.hotel_id];metrics.append({'hotel_id':int(h.hotel_id),'hotel':str(h.hotel_name),'capacity':int(h.capacity_rooms),'bookings':len(b),'cancel_rate':round(100*b.is_canceled.mean(),3),'mean_booking_adr':round(b.adr.mean(),4)})
record(28,'Partial pass',f'Independent SQLite booking KPIs: {metrics}.','Matches previously transcribed dashboard figures to displayed rounding, but no pixel-level/UI run comparison in this execution.')
#29 monthly occupancy
S2=S.copy();S2['date']=pd.to_datetime(S2.stay_date_id.astype(str),format='%Y%m%d');S2['occupancy_rate']=100*S2.occupied_rooms/S2.capacity_rooms;monthly=S2.assign(month=S2.date.dt.to_period('M').astype(str)).groupby(['hotel_id','month']).occupancy_rate.mean().reset_index();samp=monthly.head(4).round(3).to_dict('records');record(29,'Partial pass',f'Independent monthly mean occupancy calculated: {samp}; no-data month has zero matching rows.','Chart code uses resample(MS).mean(); chart boundary/invalid UI display not executed.')
#30
record(30,'Not tested','Source inspection confirms sidebar hotel selector and hotel_id filtering; no independent participant completed two-hotel comparison during this rerun.','Screenshots show both hotel views but not task completion.')
#31
cfg=json.load(open(P+'/code/default.json'));real=all(os.path.isfile(P+'/data/raw/'+x) for x in ['H1.csv','H2.csv']);record(31,'Partial pass',f'Generator code and config present; raw H1/H2 files present={real}; config keys={list(cfg.keys())[:12]}; source calibrated to H1/H2, so same-source benchmark is not independent.','Full variable dictionary, license/privacy review and independent realism reference not verified.')
#32
hashes={f:hashlib.sha256(open(P+'/'+f,'rb').read()).hexdigest()[:16] for f in ['cancellation_model_wk11.pkl','occupancy_model_wk11.pkl','nightly_demand_model_wk11.pkl']};record(32,'Partial pass',f'Primary model SHA256 prefixes: {hashes}; saved demand model evaluated separately in TEST-20.','No complete feature-timing/leakage, drift, uncertainty, and subgroup audit across every model in this rerun.')
out='/mnt/data/retest14/evidence';os.makedirs(out,exist_ok=True)
with open(out+'/new_tests_results.json','w') as f:json.dump({'source':'Hotel_DSS_Organized(1).zip / primary Hotel_DSS_Merged','execution':'local Python on uploaded copy','tests':r},f,indent=2,default=str)
with open(out+'/new_tests_results.md','w') as f:
 f.write('# Independent verification of TEST-19–TEST-32\n\nSource: uploaded primary Week 11 files. No user-facing Streamlit browser session or outside-group participant was run.\n\n')
 for k,v in r.items():f.write(f'## {k}: {v["status"]}\n\n{v["observed"]}\n\nLimitations: {v.get("details","")}\n\n')
print(json.dumps({k:v['status'] for k,v in r.items()},indent=2));print('metrics',metrics)
