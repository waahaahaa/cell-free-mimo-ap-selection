from study import OUT, ANT, USERS, network, choose, bound, instantaneous
import numpy as np
import pandas as pd


def guarded(gain, selected, mode='Guard'):
    rows = np.arange(USERS)
    costs = gain * (1 + gain.sum(axis=0))
    def alternatives(values):
        chosen = values[rows[:,None],selected]
        total = chosen.sum(axis=1,keepdims=True)
        return total[:,:,None], (total-chosen)[:,:,None] + values[:,None,:]
    signal, test = alternatives(gain)
    cost, denom = alternatives(costs)
    squares, updated = alternatives(gain**2)
    proxy = (ANT * test**2 + updated) / (denom - updated)
    initial = (ANT * signal**2 + squares) / (cost - squares)
    utility = test**2 / denom
    allowed = proxy > initial
    if mode != 'Proxy':
        allowed &= utility > signal**2 / cost
    allowed[rows[:,None],:,selected] = False
    ranked = np.where(allowed,utility if mode == 'Screen' else proxy,-np.inf).reshape(USERS,-1)
    slot, new = np.divmod(ranked.argmax(axis=1),gain.shape[1])
    accept = np.isfinite(ranked.max(axis=1))
    result = selected.copy()
    result[rows[accept],slot[accept]] = new[accept]
    assert np.all(np.diff(np.sort(result,axis=1),axis=1)>0)
    if mode != 'Proxy':
        assert np.all(bound(gain,result) >= bound(gain,selected)-1e-10)
    return result


def proxy_score(gain, links):
    useful = np.take_along_axis(gain,links,axis=1)
    return (ANT*useful.sum(axis=1)**2+(useful**2).sum(axis=1))/(useful*(1+gain.sum(axis=0)[links]-useful)).sum(axis=1)


def validate():
    records = []
    details = []
    for drop in range(200,400):
        pos, dist, gain = network(drop,80,8)
        methods = dict(choose(pos,dist,gain,4))
        methods['Guard'] = guarded(gain,methods['Greedy'])
        approved = proxy_score(gain,methods['Swap']) > proxy_score(gain,methods['Greedy'])
        methods['Veto'] = np.where(approved[:,None],methods['Swap'],methods['Greedy'])
        for name, rates in instantaneous(gain,drop,methods):
            chosen = methods[name]
            if name in ('Guard','Swap','Veto'):
                changes = np.any(np.sort(chosen,axis=1)!=np.sort(methods['Greedy'],axis=1),axis=1)
            scores = bound(gain,chosen)
            if name in ('Guard','Veto'):
                if np.any(changes & ((proxy_score(gain,chosen)<=proxy_score(gain,methods['Greedy'])) | (scores<=bound(gain,methods['Greedy'])))):
                    raise ValueError('Non-improving guarded exchange')
            records.append([drop,name,scores.sum(),rates.sum(),changes.sum() if name in ('Guard','Swap','Veto') else None])
            for user, links in enumerate(chosen):
                details.append([drop,name,user,' '.join(map(str,links)),scores[user],rates[user]])
    pd.DataFrame(details,columns=['drop','method','user','aps','bound','instant']).to_csv(OUT/'validation_users.csv',index=False)
    frame = pd.DataFrame(records,columns=['drop','method','bound','instant','changes'])
    frame.to_csv(OUT/'validation.csv',index=False)
    print(frame.groupby('method').mean())
    for metric in ['instant','bound']:
        totals = frame.pivot(index='drop',columns='method',values=metric)
        for baseline in ['Greedy','Swap','Power']:
            delta = totals.Guard-totals[baseline]
            print(metric,baseline,delta.mean(),1.96*delta.sem(),(delta>1e-9).sum())


if __name__ == '__main__':
    validate()
