"""Run from this directory after collecting speed_windows.csv. Only aggregate statistics."""
import numpy as np
import pandas as pd

PAIRS = ['5_20','5_80','20_80']
TAUS = ['5','20','80']
ALL = PAIRS + TAUS


def features(d):
    d = d.copy()
    for prefix in ('abs','masked'):
        a,b,c = (d[prefix+'_'+key] for key in PAIRS)
        for key,val in zip(TAUS,[(a+b)/2,(a+c)/2,(b+c)/2]):
            d[prefix+'_'+key] = val
        for key in ALL:
            d[prefix+'_pct_'+key] = 100*d[prefix+'_'+key]/(a+b+c)
    return d


def coef(d, key, control=False):
    if not control:
        return d.speed_px_s.corr(d[key], method='spearman')
    # Rank within each sequence before removing its linear association with ranked duration.
    chunks = []
    for _, group in d.groupby('sequence'):
        ranked = group[['speed_px_s',key,'duration_ms']].rank()
        x,y,t = ((ranked-ranked.mean()) / ranked.std()).to_numpy().T
        chunks.append([x-t*(x@t)/(t@t), y-t*(y@t)/(t@t)])
    return np.corrcoef(np.concatenate(chunks,axis=1))[0,1]


def read_data():
    src = pd.read_csv('speed_windows.csv')
    original = pd.read_csv('windows.csv')
    matched = src.merge(original,on=['sequence','first_event'],validate='one_to_one',suffixes=['','_orig'])
    assert len(matched)==len(src)
    for pair in PAIRS:
        np.testing.assert_allclose(matched['abs_'+pair],matched['abs_'+pair+'_orig'],rtol=1e-6)
    assert (src.valid_pixels>=50).all() and (src.gt_ms>0).all()
    return features(src)


def main():
    raw = read_data()
    d = raw[raw.covered==1]
    rows = []
    def collect(name,sub,ctrl=False):
        for key in ALL:
            r = [name,len(sub),key]
            for kind in ('abs','abs_pct','masked','masked_pct'):
                r.append(coef(sub,kind+'_'+key,ctrl))
            if not ctrl:
                for m in ['abs','share']:
                    r.append(sub['local_'+m+'_rho_'+key].median())
                for q in [0,3]:
                    r.append(sub.loc[pd.qcut(sub.speed_px_s,4,labels=False)==q,'abs_pct_'+key].mean())
            rows.append(r)
    collect('contained',d)
    collect('midpoint',raw)
    collect('within_sequence_adjust_duration',d,True)
    for seq,sub in d.groupby('sequence'):
        collect(seq,sub)
    pd.DataFrame(rows,columns=['group','n','ms','strength_rho','share_rho','masked_strength_rho','masked_share_rho',
                               'median_local_strength_rho','median_local_share_rho','slow_quartile_mean_pct',
                               'fast_quartile_mean_pct']).to_csv('speed_summary.csv',index=False,float_format='%.6f')
    print(raw.groupby('sequence').covered.agg(['count','sum']))
    print(d.speed_px_s.describe(), 'speed-duration',coef(d,'duration_ms'))
    print(pd.read_csv('speed_summary.csv',dtype={'ms':str}).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
