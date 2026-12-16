import numpy as np
import pandas as pd
from study import OUT


def compare():
    validation = pd.read_csv(OUT/'validation.csv')
    records = []
    for metric in ['bound','instant']:
        totals = validation.pivot(index='drop',columns='method',values=metric)
        delta = totals.Swap-totals.Greedy
        radius = 1.96*delta.sem()
        records.append(['validation',metric,'Swap-Greedy',delta.mean(),delta.mean()-radius,delta.mean()+radius])
    frame = pd.read_csv(OUT/'supplement.csv')
    assert len(frame)==57600 and not frame.duplicated(['case','drop','method','user']).any()
    rng = np.random.default_rng(20261216)
    for case,part in frame.groupby('case'):
        totals = part.groupby(['drop','method'])[['instant','changed']].sum().unstack()
        counts = totals.changed
        assert (counts.Guard<=counts.Swap).all()
        fraction = counts.Guard/counts.Swap.clip(lower=1)
        rates = totals.instant
        thin = rates.Greedy + fraction*(rates.Swap-rates.Greedy)
        delta = rates.Guard-thin
        means = rng.choice(delta.to_numpy(),(5000,len(delta))).mean(axis=1)
        records.append([case,'instant','Guard-LocalThin',delta.mean(),*np.quantile(means,[.025,.975])])
        if case=='B4':
            users = part.pivot(index=['drop','user'],columns='method',values='instant')
            print('Losses vs Greedy:',(users.Swap<users.Greedy).sum(),(users.Guard<users.Greedy).sum())
            print('Guard-Screen differences:',(users.Screen!=users.Guard).sum())
    output = pd.DataFrame(records,columns=['case','metric','contrast','mean','low','high'])
    output.to_csv(OUT/'diagnostics.csv',index=False)
    print(output)


if __name__ == '__main__':
    compare()
