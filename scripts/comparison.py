"""Render the matched historical comparison using only aggregate MAEs."""
import csv
import sys
from pathlib import Path

def render(root):
    source=root/'outputs/factorial_20261215/results/factorial_metrics.csv'
    with source.open() as f:
        rows=[r for r in csv.DictReader(f) if (r['split'],r['slice'],r['value'])==('historical','opening','five_open_reference')]
    scores={r['model']:float(r['MAE']) for r in rows}
    if len(rows)!=16 or len(scores)!=16 or any(int(r['n'])!=309 for r in rows):
        raise ValueError('Expected 16 models on the matched 309 rounds')
    low,high=min(scores.values()),max(scores.values())
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 232" font-family="Arial,sans-serif" fill="#103d38">',
           '<rect width="880" height="232" rx="14" fill="#f3f7f4"/>',
           '<text x="22" y="32" font-size="21" font-weight="bold">Total occupancy error · 309 historical rounds</text>',
           '<text x="22" y="56" font-size="15">Mean absolute error in people. Darker cells indicate lower error.</text>']
    for i,d in enumerate('D1 D2 D3a D3b D4 D5 D6 D7'.split()):
        x=94+i*96
        lines.append(f'<text x="{x+45}" y="89" text-anchor="middle">{d}</text>')
        for j,a in enumerate(['A3d','A4']):
            y=100+56*j
            if not i:
                lines.append(f'<text x="23" y="{y+31}" font-weight="bold">{a}</text>')
            v=scores[a+'+'+d]
            k=min(4,int((v-low)/(high-low)*5))
            color=['#09554c','#20746a','#a0d6c6','#c6e7dc','#e0ede9'][k]
            ink='#fff' if k<2 else '#133831'
            lines.extend([f'<rect x="{x}" y="{y}" width="90" height="50" rx="6" fill="{color}"/>',
                          f'<text x="{x+45}" y="{y+31}" text-anchor="middle" fill="{ink}">{v:.2f}</text>'])
    return '\n'.join(lines+['</svg>',''])

if __name__=='__main__':
    print(render(Path(sys.argv[1])),end='')
