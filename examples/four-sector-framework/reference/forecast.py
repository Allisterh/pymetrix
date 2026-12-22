"""Synthetic four-sector annual projection. Run from a Python environment with both candidate sources."""
from pathlib import Path
import numpy as np
import pandas as pd
import pymetrix as pm
from pymetrix_macro import ModelSource

OUT = Path(__file__).resolve().parent
FLOW = """exogenous
 gdp = 0
 gov = 0
 exports = 0
 imports = 0
 transfers = 0
 foreign = 0
 nonbank = 0
 income = 0
 capital = 0
 credit = 0
variables
 revenue = 0
 deficit = 0
 bank = 0
 debt = 0
 current = 0
 reserves = 0
 claims = 0
 money = 0
equations
 taxes: revenue = 0.19*gdp
 budget: deficit = gov + transfers - revenue
 financing: bank = deficit - foreign - nonbank
 debt_roll: debt = debt[-1] + deficit
 external: current = exports - imports + income
 bop: reserves = reserves[-1] + current + foreign + capital
 domestic: claims = claims[-1] + bank
 monetary: money = reserves + claims + credit
"""
MODEL = ModelSource(FLOW).build().model
STOCK = ['debt','reserves','claims']
REAL = ['gdp','cons','inv','gov','exports','imports']
FIXED = ['gov','exports']
SD = dict(gdp=12, cons=7, inv=9, imports=6)

def accounts(x, opening):
    # Prepend one observed period for lagged stocks and solve only the new years.
    start = x.index[0]-1
    data = x.reindex(x.index.insert(0,start)).copy()
    for k in STOCK:
        data[k] = float(opening[k])
    sol = MODEL.solve(pm.Dataset.from_frame(data), (str(x.index[0]), str(x.index[-1])))
    out = x.copy()
    for k in STOCK + ['revenue','deficit','bank','current','money']:
        out[k] = sol.frame.loc[x.index,k]
    return out

def history():
    rng = np.random.default_rng(31)
    t = np.arange(20)
    y = 550*1.045**t * np.exp(rng.normal(0,.012,20))
    h = pd.DataFrame(index=pd.period_range('2006',periods=20,freq='Y'))
    for k,ratio in dict(gdp=1,gov=.17,inv=.22,exports=.30,imports=.33,credit=.46).items():
        h[k] = y*(ratio + (rng.normal(0,.006,20) if k!='gdp' else 0))
    h['cons'] = h.gdp-h.inv-h.gov-h.exports+h.imports
    for k,r in dict(transfers=.05,foreign=.01,nonbank=.007,income=.005,capital=.023).items():
        h[k] = r*y
    h['deflator'] = 100*1.02**(t-19)
    return accounts(h,dict(debt=230,reserves=150,claims=60))

def preliminary(h):
    def candidates(train, k, horizon):
        theta = pm.Theta(k).fit(pm.Dataset.from_frame(train)).forecast(horizon=horizon).frame['forecast']
        drift = (train[k].iloc[-1]/train[k].iloc[-9])**(1/8)
        return pd.DataFrame(dict(theta=theta, trend=train[k].iloc[-1]*drift**np.arange(1,horizon+1)))
    scores = {}
    x = pd.DataFrame(index=pd.period_range(h.index[-1]+1,periods=5,freq='Y'))
    for k in ['gdp','cons','inv','exports','imports','credit']:
        errors = []
        for end in range(len(h)-7,len(h)-2):
            pred = candidates(h.iloc[:end],k,3)
            errors.append(pred.sub(h[k].iloc[end:end+3],axis=0))
        rmse = (pd.concat(errors).pow(2).mean())**0.5
        scores[k] = dict(**rmse, selected=rmse.idxmin())
        x[k] = candidates(h,k,5)[rmse.idxmin()]
    for k in ['gov','transfers','foreign','nonbank','income','capital','deflator']:
        x[k] = h[k].iloc[-1]*(1.02 if k=='deflator' else 1.04)**np.arange(1,6)
    return x, pd.DataFrame(scores).T

def balance(x):
    d = pm.Dataset.from_frame(x[REAL])
    c = pm.Constraints.from_identities(d,'gdp = cons + inv + gov + exports - imports')
    fit = pm.reconcile(d,constraints=c,method='weighted',fixed=FIXED,
                       weights={k:v*v for k,v in SD.items()},
                       bounds={k:(0,None) for k in SD},smoothness={'cons':0.25})
    y = x.copy()
    y[REAL] = fit.series[REAL]
    return y

def residuals(y,opening):
    def delta(k):
        return y[k]-y[k].shift(1,fill_value=opening[k])
    return pd.DataFrame(dict(
        expenditure=y.gdp-y.cons-y.inv-y.gov-y.exports+y.imports,
        taxes=y.revenue-.19*y.gdp,
        budget=y.deficit-y.gov-y.transfers+y.revenue,
        financing=y.deficit-y.foreign-y.nonbank-y.bank,
        debt_roll=delta('debt')-y.deficit,
        trade_income=y.current-y.exports+y.imports-y.income,
        bop=delta('reserves')-y.current-y.foreign-y.capital,
        claims_roll=delta('claims')-y.bank,
        money=y.money-y.reserves-y.claims-y.credit))

def project(h,raw,shock):
    x = raw.copy()
    # Export loss passes partly to imported inputs and private spending.
    loss = raw.exports*np.asarray(shock)
    for k,beta in dict(exports=1,imports=.35,cons=.10,inv=.05,gdp=.80).items():
        x[k] -= beta*loss
    opening = h.iloc[-1]
    y = accounts(balance(x),opening)
    checks = residuals(y,opening)
    np.testing.assert_allclose(checks,0,atol=1e-7)
    np.testing.assert_allclose(y[FIXED],x[FIXED],rtol=0,atol=1e-8)
    if not np.isfinite(y).all().all():
        raise ValueError("Non-finite forecast")
    real = y.gdp/y.deflator
    y['growth'] = 100*(real/real.shift(1,fill_value=opening.gdp/opening.deflator)-1)
    y['debt_pct'] = 100*y.debt/y.gdp
    y['cover'] = 12*y.reserves/y.imports
    return x,y,checks

SHOCK = [0.10,0.07,0.04,0.02,0]
def main():
    h = history()
    raw, scores = preliminary(h)
    scores.to_csv(OUT/"selection.csv")
    h.to_csv(OUT/'history.csv')
    for name,path in [('baseline',[0]*5),('stress',SHOCK)]:
        x,y,c = project(h,raw,path)
        for suffix,df in [('inputs',x),('forecast',y),('adjustments',y[REAL]-x[REAL]),('checks',c)]:
            df.to_csv(OUT/f'{name}_{suffix}.csv')
        print(name, 'max error',c.abs().max().max())
        print(y[['growth','deficit','debt_pct','current','cover','bank','money']].round(2))

if __name__=='__main__':
    main()
