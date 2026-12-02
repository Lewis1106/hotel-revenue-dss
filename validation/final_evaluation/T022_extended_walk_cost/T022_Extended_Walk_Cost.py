"""T020: Historical hotel-night replay of overbooking authorization strategies.
Research simulation only. Individual multi-night bookings are replayed independently per night,
so booking acceptance consistency, substitution, customer behavior and displacement are not modeled.
"""
from pathlib import Path
import sqlite3,json,zipfile,math
import numpy as np,pandas as pd
from scipy.stats import binom
ROOT=Path(__file__).resolve().parents[3]
DB=ROOT/'data/final/hotel_dss.db'
OUT=Path(__file__).resolve().parent; OUT.mkdir(exist_ok=True)
with sqlite3.connect(DB) as con:
    b=pd.read_sql("select booking_id,hotel_id,booking_date_id,arrival_date_id,total_nights,is_canceled,reservation_status,status_date_id,adr from fact_booking",con)
    d=pd.read_sql("select f.*,c.full_date,c.month from fact_daily_stay f join dim_date c on c.date_id=f.stay_date_id",con)
    costs=pd.read_sql("select * from dim_cost_parameter",con)
    hotels=pd.read_sql("select * from dim_hotel",con)
d=d[d.stay_date_id<20170901].copy()
for fld in ['arrival_date_id','booking_date_id']:
 b[fld.replace('_id','')]=pd.to_datetime(b[fld].astype(str),format='%Y%m%d')
b['show']= (b.reservation_status=='Check-Out').astype(np.int8)
b['arrival_month']=b.arrival_date.dt.month
# Booking-night expansion, historical ordering by booking creation, then stable booking ID.
exp=b.loc[b.index.repeat(b.total_nights)].copy()
exp['offset']=exp.groupby(level=0).cumcount().to_numpy()
exp['stay_date']=exp.arrival_date+pd.to_timedelta(exp.offset,unit='D')
exp['stay_date_id']=exp.stay_date.dt.strftime('%Y%m%d').astype(int)
exp=exp[exp.stay_date_id.isin(d.stay_date_id)].sort_values(['hotel_id','stay_date_id','booking_date_id','booking_id']).copy()
# Some source rows from day-of-booking may include missing or non-positive ADR, so fixed hotel-level ADR needed for cost proxy.
# Use prior period median ADR only, and assumptions in dim_cost_parameter.
val_start=pd.Timestamp('2016-10-18'); test_start=pd.Timestamp('2017-03-26')
segments={'validation':(val_start,pd.Timestamp('2017-03-25')),'test':(test_start,pd.Timestamp('2017-08-31'))}
# Cancellation probabilities inferred from prior ARRIVAL dates; one estimate per hotel/month with smoothing.
def prior_rates(cutoff):
 hist=b[b.arrival_date<cutoff-pd.Timedelta(days=30)]
 counts=hist.groupby(['hotel_id','arrival_month']).is_canceled.agg(['sum','count'])
 glob=hist.groupby('hotel_id').is_canceled.mean()
 out={}
 for h in [1,2]:
  for m in range(1,13):
   n=int(counts.loc[(h,m),'count']) if (h,m) in counts.index else 0
   s=int(counts.loc[(h,m),'sum']) if (h,m) in counts.index else 0
   # 100 pseudocounts from historical hotel mean stabilizes rare month estimates.
   out[(h,m)]=(s+100*float(glob[h]))/(n+100)
 return out,glob.to_dict(),len(hist)
val_rates,val_glob,val_history=prior_rates(val_start)
test_rates,test_glob,test_history=prior_rates(test_start)
# Policies set allowable booking commitments B = capacity + k, not guaranteeing sales.
# DSS: choose authorization minimizing expected underfill/walk cost under binomial survival
# and a 5% walk probability constraint at full authorized inventory.
# Full-inventory assumption differs from actual low-demand replay; both included transparently.
def dss_k(C,p,spoil,walk,max_k=100,risk=.05):
 ks=np.arange(max_k+1); n=C+ks
 # Show-ups Binomial(n, 1-p)
 # Expected walked = E[(X-C)+] = n*q*P(Bin(n-1,q)>=C) - C*P(Bin(n,q)>=C+1)
 q=1-p
 walk_prob=binom.sf(C,n,q)
 expected_walk=n*q*binom.sf(C-1,n-1,q)-C*walk_prob
 expected_empty=C-n*q+expected_walk
 cost=expected_empty*spoil+expected_walk*walk
 ok=np.where(walk_prob<=risk+1e-12)[0]
 chosen=int(ok[np.argmin(cost[ok])]) if len(ok) else 0
 return chosen, float(walk_prob[chosen]), float(cost[chosen]),bool(len(ok))
# Original fixed buffer 10 is an explicit prespecified illustrative baseline (not tuned on holdout).
# Cancellation-rate policy uses authorized = cap/(1-p) as described in Week 5 deliverable.
# Marginal ADR uses historical median by hotel from label-available period; no future price information.
def evaluate(period,walk_multiplier):
 cutoff,end=segments[period];rates,glob,hist_size=(val_rates,val_glob,val_history) if period=='validation' else (test_rates,test_glob,test_history)
 history=b[b.arrival_date<cutoff-pd.Timedelta(days=30)]
 adr_by_h=history[(history.adr>0)&(history.adr<1000)].groupby('hotel_id').adr.median().to_dict()
 settings=costs.set_index('hotel_id')
 nights=d[(pd.to_datetime(d.full_date)>=cutoff)&(pd.to_datetime(d.full_date)<=end)].copy()
 night_groups={(h,t):g for (h,t),g in exp[(exp.stay_date>=cutoff)&(exp.stay_date<=end)].groupby(['hotel_id','stay_date_id'],sort=False)}
 rows=[]
 for r in nights.itertuples(index=False):
  h=int(r.hotel_id); date=int(r.stay_date_id); C=int(r.capacity_rooms); m=int(r.month)
  allbook=night_groups.get((h,date))
  shows=allbook.show.to_numpy(dtype=np.int8) if allbook is not None else np.empty(0,dtype=np.int8)
  p=rates[(h,m)];adr=float(adr_by_h[h]);spoil=adr*float(settings.loc[h,'contribution_margin_pct']);walk=adr*walk_multiplier
  k_dss,fullrisk,fullcost,feas=dss_k(C,p,spoil,walk)
  ks={'no_overbooking':0,'fixed_10_rooms':10,'cancellation_rate_formula':min(100,max(0,int(round(C/(1-p)-C)))),'dss_cost_risk_monthly':k_dss}
  for policy,k in ks.items():
   accepted=shows[:C+k]; accepted_n=min(len(shows),C+k); actual_shows=int(accepted.sum())
   empty=max(0,C-actual_shows); walked=max(0,actual_shows-C)
   rejected=max(0,len(shows)-accepted_n)
   rows.append({'walk_cost_multiple':walk_multiplier,'period':period,'hotel_id':h,'stay_date':r.full_date,'capacity_rooms':C,'historical_booking_demand':len(shows),'policy':policy,'buffer_k':k,'authorized_rooms':C+k,'accepted_booking_nights':accepted_n,'rejected_booking_nights':rejected,'realized_showups_proxy':actual_shows,'empty_rooms':empty,'walked_rooms':walked,'walk_event':int(walked>0),'cancellation_rate_assumed':p,'full_inventory_walk_risk_model':fullrisk if policy=='dss_cost_risk_monthly' else np.nan,'dss_full_inventory_risk_feasible':feas if policy=='dss_cost_risk_monthly' else np.nan,'adr_assumed':adr,'spoilage_cost_per_room':spoil,'walk_cost_per_room':walk,'spoilage_cost':empty*spoil,'walk_cost':walked*walk,'total_proxy_cost':empty*spoil+walked*walk})
 return pd.DataFrame(rows),{'prior_booking_rows':hist_size,'historical_median_ADR':adr_by_h,'global_cancellation_rate_by_hotel':glob}
# Re-optimize the dynamic DSS authorization for each cost multiple; other three policies remain fixed.
all_frames=[]; prior_meta={}
for mult in [1.0,2.0,3.0,5.0,8.0,9.0,9.5,10.0,12.0]:
 for period in ['validation','test']:
  frame,info=evaluate(period,mult)
  all_frames.append(frame)
  prior_meta[f'{mult}x_{period}']=info
allres=pd.concat(all_frames,ignore_index=True)
allres.to_csv(OUT/'T022_Extended_Walk_Cost_Nightly_Replay.csv',index=False)
summary=allres.groupby(['walk_cost_multiple','period','policy'],sort=False).agg(hotel_nights=('stay_date','count'),avg_buffer=('buffer_k','mean'),total_accepted=('accepted_booking_nights','sum'),total_rejected=('rejected_booking_nights','sum'),total_empty=('empty_rooms','sum'),total_walked=('walked_rooms','sum'),nights_with_walk=('walk_event','sum'),total_spoilage_cost=('spoilage_cost','sum'),total_walk_cost=('walk_cost','sum'),total_proxy_cost=('total_proxy_cost','sum')).reset_index()
summary['observed_walk_night_rate']=summary.nights_with_walk/summary.hotel_nights
summary['avg_proxy_cost_per_hotel_night']=summary.total_proxy_cost/summary.hotel_nights
summary.to_csv(OUT/'T022_Extended_Walk_Cost_Summary.csv',index=False)
# Summary for each multiple and policy, with model re-optimized dynamic k.
report={'evaluation':'T021 Walk Cost Sensitivity: 1x, 2x, 3x ADR, T020 replay method held fixed; dynamic DSS reoptimized',
'assumptions':['Historical per-hotel-night replay; real booking-level all-night acceptance consistency not modeled','Cost is assumed economic penalty proxy, not realized hotel financial outcomes','Walk cost scenarios 1x 2x 3x historical median hotel ADR; empty room cost 0.7x ADR','Capacity is generated; cancellations/no-shows are held historically fixed','DSS authorization re-optimized at each cost multiplier under 5% modeled walk risk limit; fixed policy authorizations remain fixed','No new holdout dates; same period previously analyzed','Per-hotel-month cancellation probability is historical and binomial approximation; not deployed per-booking model','Historical test records end 2017-08-31 and exclude incomplete September nights'],
'prior_data':prior_meta,
'periods':{'validation':'2016-10-18 through 2017-03-25','test':'2017-03-26 through 2017-08-31'},
'summary':summary.to_dict('records')}
(OUT/'T022_Extended_Walk_Cost_Results.json').write_text(json.dumps(report,indent=2,default=lambda o:bool(o) if isinstance(o,np.bool_) else (int(o) if isinstance(o,np.integer) else float(o))))
print(summary[summary.period=='test'].to_string(index=False,float_format=lambda x:f'{x:,.3f}'))
