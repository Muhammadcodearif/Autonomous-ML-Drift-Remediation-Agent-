import pandas as pd
import numpy as np
from drift import distributions

def test_outside_reference_range():
    a,b=distributions(pd.Series(np.arange(100)),pd.Series([1000]*100))
    assert a.sum()==b.sum()==100
    assert b[-2]==100

def test_unseen_category():
    a,b=distributions(pd.Series([1,1]),pd.Series([2,2]),True)
    assert list(a)==[2,0] and list(b)==[0,2]
