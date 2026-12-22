import pytest
from forecast import history, preliminary, project, SHOCK, pm, residuals, REAL
import pandas as pd
import numpy as np

@pytest.fixture(scope='module')
def inputs():
    h = history()
    return h, preliminary(h)[0]

def test_control_and_stress(inputs):
    h,x = inputs
    _,b,_ = project(h,x,[0]*5)
    z,s,_ = project(h,x,SHOCK)
    np.testing.assert_allclose(s.exports,b.exports*(1-np.array(SHOCK)))
    np.testing.assert_allclose(s.gov,b.gov)
    np.testing.assert_allclose(s.bank-b.bank,-.19*(s.gdp-b.gdp),atol=1e-7)
    np.testing.assert_allclose(s.reserves-b.reserves,(s.current-b.current).cumsum(),atol=1e-7)
    assert s.cover.iloc[-1]<b.cover.iloc[-1]
    assert (z[REAL]-s[REAL]).abs().max().max()>0.1

def test_history_and_corruption(inputs):
    h,x = inputs
    np.testing.assert_allclose(residuals(h.iloc[1:],h.iloc[0]),0,atol=1e-7)
    _,y,_ = project(h,x,SHOCK)
    y.loc['2028','debt'] += 1
    np.testing.assert_allclose(residuals(y,h.iloc[-1]).debt_roll,[0,0,1,-1,0],atol=1e-7)

def test_impossible_lock(inputs):
    _,x = inputs
    d = pm.Dataset.from_frame(x[REAL])
    c = pm.Constraints.from_identities(d,'gdp = cons + inv + gov + exports - imports')
    with pytest.raises(pm.SpecificationError):
        pm.reconcile(d,constraints=c,method='weighted',fixed=REAL)

@pytest.mark.xfail(reason='591cf57 silently stacks reversed period and draw labels',raises=AssertionError)
def test_paths_alignment():
    a = pd.DataFrame([[1.,2.],[3.,4.]],index=['a','b'],columns=pd.period_range('2026',periods=2,freq='Y'))
    try:
        paths = pm.Paths.from_draws({'x':a,'y':10*a.iloc[::-1,::-1]})
    except (ValueError,pm.SpecificationError):
        return
    np.testing.assert_array_equal(paths.values[:,2:],10*paths.values[:,:2])

def test_stock_target_with_matrix():
    # Historical debt 100, preferred deficits 8 and 8, required terminal debt 110.
    # Only deficits have weight in the objective here. Eliminate the stocks by summing.
    years = pd.period_range('2026',periods=2,freq='Y')
    d = pm.Dataset.from_frame(pd.DataFrame({'deficit':[8.,8.]},index=years))
    c = pm.Constraints.from_matrix([[1.,1.]],[110.-100.],names=['deficit'],
                                   index=years,labels=['terminal debt'])
    fit = pm.reconcile(d,constraints=c,method='weighted')
    np.testing.assert_allclose(100+fit.series.deficit.cumsum(),[105.,110.])
