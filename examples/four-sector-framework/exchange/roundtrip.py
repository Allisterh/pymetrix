"""Local contract demonstration for trusted synthetic fixtures. No Workbench server required."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import pymetrix as pm
from pymetrix_macro import ModelSource

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reference'))
from forecast import FLOW

def read(name):
    data = pd.read_csv(ROOT/'reference'/f'{name}.csv', index_col=0)
    data.index = pd.PeriodIndex(data.index.astype(str),freq='Y')
    return data

history = read('history')
base = read('baseline_forecast')

def capture(obj):
    if isinstance(obj, ModelSource):
        return dict(kind='model',source=obj.text)
    # The fixture records the estimator at fit time instead of guessing it from output.
    formula, method = obj
    if method != 'OLS':
        raise ValueError('unsupported_method')
    return dict(kind='estimation',formula=formula,method=method,sample=['2006','2025'])

def run(spec):
    if spec['kind']=='estimation':
        if spec['method']!='OLS':
            raise ValueError('unsupported_method')
        lo,hi=spec['sample']
        fit=pm.Equation(spec['formula']).fit(pm.Dataset.from_frame(history.loc[lo:hi]),method=pm.OLS())
        return dict(names=list(fit.params.names),coef=fit.params.values.tolist(),
                    cov=fit.params.cov.tolist(), fitted=fit.fitted.tolist(),
                    periods=list(map(str,fit.fitted.index)))
    if spec['kind']!='model':
        raise ValueError('unsupported_kind')
    model=ModelSource(spec['source']).build().model
    inputs=base[['gdp','gov','exports','imports','transfers','foreign','nonbank','income','capital','credit']]
    data=pd.concat([history.iloc[-1:][inputs.columns],inputs])
    for stock in ['debt','claims','reserves']:
        data[stock]=history[stock].iloc[-1]
    sol=model.solve(pm.Dataset.from_frame(data),('2026','2030'))
    return {k:sol.frame.loc[base.index,k].tolist() for k in
            ['debt','revenue','deficit','bank','claims','current','reserves','money']}

def exchange(folder):
    # A stand-in for a Workbench catalogue. Each file has a separate submission ID.
    live={'budget':(4,capture(ModelSource(FLOW))),
          'imports':(2,capture(('imports ~ gdp','OLS')))}
    original=json.dumps(live)
    drafts={}
    def pull(key):
        rev,spec=live[key]
        path=folder/(key+'.json')
        path.write_text(json.dumps(dict(schema=1,origin=[key,rev],spec=spec)))
        return json.loads(path.read_text())
    def submit(name,packet):
        path=folder/(name+'.return.json')
        path.write_text(json.dumps(packet,indent=2))
        received=json.loads(path.read_text())
        if received['schema']!=1:
            raise ValueError('wrong_schema')
        spec=received['spec']
        if received['origin']:
            key,rev=received['origin']
            if rev!=live[key][0]:
                raise ValueError('stale_revision')
            if spec['kind']!=live[key][1]['kind']:
                raise ValueError('kind_changed')
        # Simulate a separate, authorised validation action on trusted data.
        result=run(spec)
        drafts[name]=(received,result)
        return result

    for key in live:
        packet=pull(key)
        result=submit(key+'_unchanged',packet)
        assert result==run(live[key][1])
        if key=='budget':
            for k,values in result.items():
                np.testing.assert_allclose(values,base[k],rtol=0,atol=1e-7)
            revised=ModelSource(packet['spec']['source'].replace('0.19*gdp','0.20*gdp'))
            packet['spec']=capture(revised)
            local=run(packet['spec'])
            accepted=submit('tax_revision',packet)
            assert accepted==local
            np.testing.assert_allclose(accepted['debt'],base.debt-(.01*base.gdp).cumsum(),rtol=0,atol=1e-7)
            print('2030 debt reduction',round(base.debt.iloc[-1]-accepted['debt'][-1],6))
        else:
            packet['spec']=capture(('imports ~ gdp + inv','OLS'))
            local=run(packet['spec'])
            accepted=submit('import_revision',packet)
            assert accepted==local and accepted['names']==['const','gdp','inv']
    for name,obj in [('new_credit',('credit ~ gdp','OLS')),
                     ('new_budget',ModelSource(FLOW.replace('0.19*gdp','0.18*gdp')))]:
        spec=capture(obj)
        local=run(spec)
        assert submit(name,dict(schema=1,origin=None,spec=spec))==local
    conflict=pull('imports')
    conflict['origin'][1]-=1
    try:
        submit('outdated',conflict)
    except ValueError as e:
        assert str(e)=='stale_revision'
    else:
        raise AssertionError('stale edit accepted')
    assert original==json.dumps(live) and len(drafts)==6
    print('PASS: two unchanged, two edits, two new, stale edit rejected, live catalogue unchanged')

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        exchange(Path(tmp))
