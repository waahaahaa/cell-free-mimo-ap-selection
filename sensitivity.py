from itertools import combinations
import numpy as np
import pandas as pd
from study import ANT, OUT, USERS, network, choose, bound, instantaneous
from guard import guarded


def conditional(gain, user, before, after, drop):
    rng = np.random.default_rng([71913,drop,user])
    union = np.union1d(before,after)
    norms = rng.gamma(ANT, gain[user,union], (8192,len(union)))
    weights = rng.exponential(size=(8192,USERS))
    weights[:,user] = 0
    disturbance = 1 + weights @ gain[:,union]
    def samples(links):
        values = norms*np.isin(union,links)
        return np.log2(1+values.sum(axis=1)**2/(values*disturbance).sum(axis=1))
    return samples(after)-samples(before)


def run():
    records, detail, exact = [], [], []
    sets = np.array(list(combinations(range(32),4)))
    for drop in range(200,400):
        pos, dist, original = network(drop,80,8)
        for snr in (0,10,20,30):
            gain = original*10**((snr-30)/10)
            options = dict(choose(pos,dist,gain,4))
            start = options['Greedy']
            options['Guard'] = guarded(gain,start)
            if snr==30 and drop<250:
                costs = gain*(1+gain.sum(axis=0))
                best = np.array([sets[(row[sets].sum(axis=1)**2/cost[sets].sum(axis=1)).argmax()] for row,cost in zip(gain,costs)])
                if (bound(gain,best)+1e-10<bound(gain,options['Swap'])).any():
                    raise ValueError('Exhaustive bound violation')
                subset = {'Greedy':start,'Swap':options['Swap'],'Exact':best}
                for name,rate in instantaneous(gain,drop,subset):
                    exact.append([drop,name,bound(gain,subset[name]).sum(),rate.sum()])
            for name in ('Swap','Guard'):
                target = options[name]
                changes = np.flatnonzero(np.any(start!=target,axis=1))
                delta = np.zeros(2)
                for user in changes:
                    samples = conditional(gain,user,start[user],target[user],drop)
                    delta += [samples[:2048].mean(),samples.mean()]
                    values = gain[user,np.stack([start[user],target[user]])]
                    signal = values.sum(axis=1)
                    concentration = (values**2).sum(axis=1)/signal**2
                    detail.append([drop,snr,name,user,*signal,*concentration,samples.mean()])
                records.append([drop,snr,name,len(changes),(bound(gain,target)-bound(gain,start)).sum(),*delta])
    frame = pd.DataFrame(records,columns=['drop','snr','method','changes','bound_delta','delta2048','delta8192'])
    frame.to_csv(OUT/'snr.csv',index=False)
    cases = pd.DataFrame(detail,columns=['drop','snr','method','user','old_A','new_A','old_H','new_H','delta8192'])
    cases.to_csv(OUT/'cases.csv',index=False)
    bench = pd.DataFrame(exact,columns=['drop','method','bound','instant'])
    bench.to_csv(OUT/'exact.csv',index=False)
    print(bench.groupby('method').mean())
    groups = frame.groupby(['snr','method'])
    print(groups.mean().assign(half=groups.delta8192.sem()*1.96))
    print(cases.query('snr==30 and method=="Swap"').mean(numeric_only=True))
    print(cases.query('snr==30 and ((drop==294 and user==8) or (drop==360 and user==2))').to_string(index=False))


if __name__=='__main__':
    run()
