"""Локальні розрахунки. Жодних зовнішніх запитів."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

SCHEMA = {
    'users': 'user_id registration_date country platform marketing_channel',
    'events': 'user_id event_name event_timestamp event_params',
    'subscriptions': 'subscription_id user_id start_date end_date amount currency plan_type',
}
DIMS = ['platform', 'channel', 'country']
LABELS = {'purchase': 'Перша покупка', 'trial': 'Старт пробного періоду',
          'w1': 'Повернення у W1', 'verified': 'Підтверджена підписка'}
UNKNOWN = 'Невідомо'


def read_csv(path, name):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(SCHEMA[name].split()) - set(raw)
    if missing:
        raise ValueError(f'{name}.csv без полів {sorted(missing)}')
    if raw.empty:
        raise ValueError(f'{name}.csv не містить рядків')
    raw = raw[SCHEMA[name].split()]
    df = raw.replace(['','null','NULL','NaN','NA'], np.nan)
    info = dict(rows=len(df), exact=int(raw.duplicated().sum()),
                parsed=int(df.duplicated().sum()), fields={})
    for col in df:
        kind = ('ID' if col.endswith('_id') else 'дата й час' if col.endswith('timestamp')
                else 'дата' if col.endswith('date') else 'число' if col == 'amount' else 'текст')
        info['fields'][col] = [str(raw[col].dtype), kind, int(df[col].isna().sum()),
                               int(df[col].nunique())]
    return df.drop_duplicates().copy(), info


def dates(s, fmt, alt=None):
    v = pd.to_datetime(s, format=fmt, errors='coerce')
    if alt:
        v = v.fillna(pd.to_datetime(s, format=alt, errors='coerce'))
    return v


def prepare(folder, cutoff):
    stop = pd.Timestamp(cutoff).normalize() + pd.Timedelta(days=1)
    if pd.isna(stop) or stop.tz is not None:
        raise ValueError('Потрібна дата без часового поясу')
    tables, audit = {}, {}
    for name in SCHEMA:
        tables[name], audit[name] = read_csv(Path(folder)/(name+'.csv'), name)
    users, events, subs = (tables[k] for k in SCHEMA)
    if users.user_id.isna().any() or users.user_id.duplicated().any():
        raise ValueError('Відсутній або суперечливий ID профілю')
    u = users.set_index('user_id', verify_integrity=True)
    u['reg'] = dates(u.registration_date, '%Y-%m-%d', '%d.%m.%Y')
    u['platform'] = u.platform.str.strip().str.lower().replace(
        {'ios':'iOS','android':'Android'}).fillna(UNKNOWN)
    u['channel'] = u.marketing_channel.str.strip().str.lower().fillna(UNKNOWN)
    u['country'] = u.country.str.strip().str.upper().replace({
        'УКРАЇНА':'UA','UKRAINE':'UA','POLAND':'PL','GERMANY':'DE','USA':'US',
        'UNITED STATES':'US','UNITED KINGDOM':'GB','UK':'GB'}).fillna(UNKNOWN)
    e = events.assign(ts=dates(events.event_timestamp, '%Y-%m-%d %H:%M:%S','%Y/%m/%d %H:%M'),
                      name=events.event_name.str.strip().str.lower().str.replace(' ','_',regex=False))
    e = e.drop_duplicates(['user_id','ts','name','event_params'])
    issue = dict(normalized=len(events)-len(e), missing=int(e.user_id.isna().sum()),
                 orphan=int((e.user_id.notna() & ~e.user_id.isin(u.index)).sum()),
                 late=int(e.ts.ge(stop).sum()), invalid=int((e.ts.isna() | e.name.isna()).sum()))
    e = e[e.user_id.isin(u.index) & e.ts.lt(stop) & e.name.notna()].copy()
    reg = e[e.name.eq('registration')].groupby('user_id').ts
    repair = u.reg.isna() | u.reg.ge(stop)
    days = e[e.name.eq('registration')].assign(day=lambda t:t.ts.dt.normalize())
    one_day = days.groupby('user_id').day.nunique().reindex(u.index).eq(1)
    u.loc[repair,'reg'] = reg.min().dt.normalize().where(one_day)
    u = u[u.reg.notna()].copy()
    issue['repaired'] = int((repair & one_day).sum())
    issue['excluded_profiles'] = len(users)-len(u)
    e = e.join(u.reg,on='user_id',how='inner',validate='many_to_one')
    issue['before'] = int(e.ts.lt(e.reg).sum())
    e = e[e.ts.ge(e.reg)].copy()
    e['age'] = (e.ts.dt.normalize()-e.reg).dt.days
    if u.empty or e.empty:
        raise ValueError('Немає пов’язаних записів до вибраної межі')
    s = subs.assign(amount=pd.to_numeric(subs.amount.str.replace(',','.',regex=False),errors='coerce'),
                    currency=subs.currency.str.upper().str.strip().replace({'$':'USD'}))
    s = s.drop_duplicates().join(u.reg,on='user_id',validate='many_to_one')
    if s.subscription_id.isna().any() or s.subscription_id.duplicated().any():
        raise ValueError('Перевірте ID підписок')
    start, end = dates(s.start_date,'%Y-%m-%d'), dates(s.end_date,'%Y-%m-%d')
    ok = (s.reg.notna() & start.ge(s.reg) & start.lt(stop) &
          (s.end_date.isna() | end.ge(start)) & s.amount.gt(0) & np.isfinite(s.amount))
    issue.update(bad_sub=len(s)-int(ok.sum()), nonpositive=int(s.amount.le(0).sum()),
                 backwards=int(end.lt(start).sum()), sub_orphan=int(s.reg.isna().sum()),
                 extra_sub=len(subs)-len(s))
    valid = s.loc[ok,['user_id']].assign(day=start[ok]).drop_duplicates()
    # Воронка з контролем послідовності й однаковим вікном D0–D27.
    previous = reg.min().reindex(u.index).fillna(u.reg)
    for col, event in [('opened','open_app'),('trial','start_trial'),('purchase','purchase')]:
        eligible = e.name.eq(event) & e.ts.ge(e.user_id.map(previous))
        previous = e[eligible].groupby('user_id').ts.min().reindex(u.index)
        u[col] = previous.lt(u.reg + pd.Timedelta(days=28))
    u['w1'] = u.index.isin(e.loc[e.name.eq('open_app') & e.age.between(7,13),'user_id'])
    matches = u.loc[u.purchase,[]].assign(day=previous.dt.normalize()).reset_index().merge(
        valid, on=['user_id','day'], validate='one_to_one')
    u['verified'] = u.index.isin(matches.user_id)
    u['complete'] = u.reg + pd.Timedelta(days=28) <= stop
    for name, kept in zip(SCHEMA,[len(u),len(e),int(ok.sum())]):
        audit[name]['kept'] = kept
    def counts(x):
        return {str(k):int(v) for k,v in x.value_counts().head(15).items()}
    return u, dict(tables=audit, issues=issue, distributions={
        **{key:counts(u[key]) for key in DIMS}, 'events':counts(e.name),
        'plans':counts(s.loc[ok,'plan_type'])})


def group_stats(g):
    return dict(n=len(g), **{m:int(g[m].sum()) for m in LABELS})


def contributions(a,b,dimension,metric):
    """Зміна частки всіх реєстрацій, що дали цільову дію в сегменті."""
    if dimension not in DIMS or metric not in LABELS or a.empty or b.empty:
        raise ValueError('Перевірте вимір, метрику та наповнення груп')
    def side(g, suffix):
        x = g.groupby(dimension)[metric].agg(['size','sum'])
        x.columns = ['n'+suffix,'k'+suffix]
        return x
    t = side(a,'a').join(side(b,'b'),how='outer').fillna(0).astype(int)
    t['pp'] = 100*(t.kb/len(b)-t.ka/len(a))
    if not np.isclose(t.pp.sum(), 100*(b[metric].mean()-a[metric].mean())):
        raise ArithmeticError('Порушено баланс внесків')
    t['name'] = t.index
    return t.sort_values('pp').to_dict('records')


def find_shift(u, metric, stop):
    # Повні календарні тижні. Лист має містити ≥10% людей і ≥50 записів.
    monday = u.reg.dt.to_period('W-SUN').dt.start_time
    mask = (monday >= u.reg.min()) & (monday + pd.Timedelta(days=34) <= stop)
    frame = u.loc[mask & u.complete].copy()
    frame['week'] = monday
    out = dict(split=None, weekly=[])
    if frame.empty:
        return out
    w = frame.groupby('week')[metric].agg(['size','sum'])
    out['weekly'] = [[d.strftime('%Y-%m-%d'),int(r['size']),int(r['sum'])] for d,r in w.iterrows()]
    if len(w)<4 or frame[metric].nunique()<2:
        return out
    x = ((frame.week - w.index.min()).dt.days//7).to_numpy()
    tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=max(50,int(np.ceil(.1*len(x)))),
                                  random_state=31).fit(x[:,None],frame[metric].astype(int))
    if tree.get_n_leaves()>1:
        right = x > tree.tree_.threshold[0]
        out.update(split=str(frame.week[right].min().date()),left=group_stats(frame[~right]),
                   right=group_stats(frame[right]))
    return out


def analyze(folder, cutoff='2026-08-05', bounds=('2026-04-01','2026-06-01','2026-08-01')):
    start, mid, finish = map(pd.Timestamp,bounds)
    stop = pd.Timestamp(cutoff).normalize()+pd.Timedelta(days=1)
    if not start < mid < finish <= stop:
        raise ValueError('Межі мають зростати, а періоди завершитися до дати зрізу включно')
    u,audit = prepare(folder, cutoff)
    def period(x,y):
        g = u[u.reg.ge(x)&u.reg.lt(y)]
        return g[g.complete],len(g)
    a, na = period(start,mid)
    b, nb = period(mid,finish)
    if a.empty or b.empty:
        raise ValueError('В одному з періодів немає профілів із повними 28 днями')
    return dict(bounds=list(bounds),cutoff=cutoff,a=group_stats(a),b=group_stats(b),
                registrations=[na,nb],audit=audit,labels=LABELS,metrics={
        m:dict(tree=find_shift(u,m,stop),segments={d:contributions(a,b,d,m) for d in DIMS})
        for m in LABELS})
