"""Build only aggregate reference curves and explicitly approved model forecasts."""
import argparse, csv, gzip, json, math
from pathlib import Path
from datetime import date, datetime, timedelta
from collections import defaultdict
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
FLOORS = ['1F','GF','LG1','LG3','LG4']
MODEL = 'A4+D4+F6d'


def phase(day, periods, holidays):
    key = day.isoformat()
    if key in holidays:
        return 'Holiday'
    for group in reversed(periods):
        for suffix, label in [('midterm_break','Break'),('exams','Exams'),('study_break','Study break'),('classes','Teaching'),('term','Short term')]:
            if any(name.endswith(suffix) and span['start'] <= key <= span['end']
                   for name, span in group['periods'].items()):
                return label
    return 'Break'


def counts(values):
    if len(values)!=5 or any(not math.isfinite(v) or v<0 for v in values):
        raise ValueError('Invalid floor forecast')
    out = [int(v) for v in values]
    for i in sorted(range(5),key=lambda i:out[i]-values[i])[:round(sum(values))-sum(out)]:
        out[i]+=1
    return out


def build(archive, calendar, approved=None):
    periods=json.loads((calendar/'calendar_periods.json').read_text())
    holidays=set(json.loads((calendar/'holidays.json').read_text()))
    def tag(d):
        return phase(d, periods, holidays)+' / '+('Weekend' if d.weekday()>4 else 'Weekday')
    pools=defaultdict(dict)
    with gzip.open(archive,'rt') as stream:
        for r in csv.DictReader(stream):
            if (r['model'],r['source'])!=('F6d','A4+D4'):
                continue
            t=datetime.fromisoformat(r['timestamp'])
            if not '2026-01-01'<=str(t.date())<='2026-11-16':
                continue
            v=[float(r['predicted_'+f]) for f in FLOORS]
            if abs(sum(v)-float(r['total']))>.001:
                raise ValueError('Unbalanced model archive')
            pools[tag(t.date()),t.hour][t.date()]=v
    refs={}
    for (label,h), rows in pools.items():
        if len(rows)>=2:
            refs.setdefault(label,{})[h]=[len(rows),*counts([mean(col) for col in zip(*rows.values())])]
    if not refs:
        raise ValueError('No forecast groups')
    days={}
    day=date(2026,11,17)
    while day<=date(2027,8,7):
        days[str(day)]=tag(day)
        day+=timedelta(days=1)
    published={}
    if approved:
        with approved.open(encoding='utf-8-sig') as file:
            reader=csv.DictReader(file)
            if set(reader.fieldnames or []) != set(['target_hkt','issue_hkt','latest_allowed_gate_hkt','scope','freeze_id','model','total',*FLOORS]):
                raise ValueError('Use the forecast_dates.py output schema only')
            for r in reader:
                if r['model']!=MODEL:
                    continue
                t=datetime.fromisoformat(r['target_hkt'])
                if t.tzinfo or t.minute or t.second or t.microsecond or str(t.date()) not in days:
                    raise ValueError('Invalid HKT hour or unsupported date')
                if datetime.fromisoformat(r['issue_hkt'])!=datetime.combine(t.date(),datetime.min.time()):
                    raise ValueError('Expected midnight issuance')
                v=[float(r[f]) for f in FLOORS]
                if not math.isclose(sum(v),float(r['total']),abs_tol=.001):
                    raise ValueError('Total mismatch')
                key=f'{t:%Y-%m-%d %H}'
                if key in published or r['scope'] not in ('five','lg1_only_confirmed'):
                    raise ValueError('Duplicate hour or invalid scope')
                if r['scope']=='lg1_only_confirmed' and sum(v)!=v[2]:
                    raise ValueError('Closed floor has occupants')
                published[key]=[r['scope'],*counts(v)]
        if not published:
            raise ValueError('Missing primary model')
    return dict(days=days,refs=refs,issued=published)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('calendar',type=Path)
    p.add_argument('--approved',type=Path)
    args=p.parse_args()
    result=build(args.archive,args.calendar,args.approved)
    target=ROOT/'website'/'estimates.js'
    target.write_text('const dataset = '+json.dumps(result,separators=(',',':'))+';\n')
    print({k:len(v) for k,v in result['refs'].items()},len(result['issued']))
