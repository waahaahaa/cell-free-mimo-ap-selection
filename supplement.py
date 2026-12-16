from guard import guarded
from study import OUT, network, choose, bound, instantaneous
import numpy as np
import pandas as pd


def simulate():
    records = []
    for drop in range(400,600):
        for case, budget, aerial in [('B4',4,8), ('B2',2,8), ('B8',8,8), ('Ground',4,0)]:
            pos, dist, gain = network(drop,80,aerial)
            chosen = dict(choose(pos,dist,gain,budget))
            methods = {name:chosen[name] for name in ('Power','Greedy','Swap')}
            for name in ('Proxy','Screen','Guard'):
                methods[name] = guarded(gain,chosen['Greedy'],name)
            for name, rates in instantaneous(gain,drop,methods):
                links = methods[name]
                changed = np.any(np.sort(links,axis=1) != np.sort(chosen['Greedy'],axis=1),axis=1)
                for user, rate in enumerate(bound(gain,links)):
                    records.append((case,drop,name,user,rate,rates[user],int(changed[user]),' '.join(map(str,links[user]))))
    frame = pd.DataFrame(records,columns=['case','drop','method','user','bound','instant','changed','aps'])
    frame.to_csv(OUT/'supplement.csv',index=False)
    return frame


def stats(frame):
    summaries = []
    rng = np.random.default_rng(20261215)
    for case, part in frame.groupby('case'):
        totals = part.groupby(['drop','method'])[['bound','instant','changed']].sum().unstack()
        indices = rng.integers(0,len(totals),size=(5000,len(totals)))
        swaps = totals.changed.Swap.to_numpy()
        guards = totals.changed.Guard.to_numpy()
        fraction = guards.sum()/swaps.sum()
        assert 0 <= fraction <= 1
        scale = guards[indices].sum(axis=1)/swaps[indices].sum(axis=1)
        for name in ['Power','Greedy','Swap','Proxy','Screen','Guard','Thin']:
            row = {'case':case,'method':name,'changes':guards.sum() if name=='Thin' else totals.changed[name].sum()}
            for metric in ['bound','instant']:
                base = totals[metric].Greedy.to_numpy()
                delta = totals[metric][name if name!='Thin' else 'Swap'].to_numpy()-base
                gain = delta.mean()*(fraction if name=='Thin' else 1)
                guard_delta = totals[metric].Guard.to_numpy()-base
                paired = guard_delta[indices].mean(axis=1)-delta[indices].mean(axis=1)*(scale if name=='Thin' else 1)
                row[metric] = base.mean()+gain
                row[metric+'_diff'] = guard_delta.mean()-gain
                row[metric+'_low'],row[metric+'_high'] = np.quantile(paired,[.025,.975])
            summaries.append(row)
    results = pd.DataFrame(summaries)
    results.to_csv(OUT/'paired.csv',index=False)
    print(results[['case','method','changes','bound','instant','instant_diff','instant_low','instant_high']].round(4).to_string(index=False))


if __name__ == '__main__':
    stats(simulate())
