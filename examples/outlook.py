"""Read the public estimates offline. Python 3.9+, standard library only."""
import argparse
from datetime import date
import json
from pathlib import Path

def lookup(day, hour):
    path = Path(__file__).resolve().parents[1] / 'website' / 'estimates.js'
    data = json.loads(path.read_text().split(' = ', 1)[1].strip().rstrip(';'))
    label = data['days'].get(day)
    issued = data['issued'].get(f'{day} {hour:02d}')
    row = issued or data['refs'].get(label, {}).get(str(hour))
    if not row:
        raise ValueError('No published estimate for this date and hour.')
    dow = date.fromisoformat(day).weekday()
    within = (8 if dow < 5 else 9 if dow == 5 else 10) <= hour < (23 if dow < 5 else 21)
    print(f'{day} {hour:02d}:00 HKT | {label}')
    print('Midnight forecast' if issued else f'Historical reference from {row[0]} days')
    print('Estimated total', sum(row[1:]))
    if within or issued:
        for floor, n in zip(['1F', 'G/F', 'LG1', 'LG3', 'LG4'], row[1:]):
            print(f'{floor:4} {n:5}')
    else:
        print('Outside standard hours. Check floor availability.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('date', nargs='?', default='2027-02-22')
    parser.add_argument('hour', nargs='?', type=int, choices=range(24), default=16)
    args = parser.parse_args()
    try:
        lookup(args.date, args.hour)
    except ValueError as exc:
        parser.error(str(exc))
