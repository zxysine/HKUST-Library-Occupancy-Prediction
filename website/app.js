const el=id=>document.getElementById(id)
const day=el('day'),hour=el('hour')
const dates=Object.keys(dataset.days).sort()
const now=new Date(Date.now()+8*3600000).toISOString()
const hours=Array.from({length:24},(_,i)=>String(i).padStart(2,'0'))
day.min=dates[0]
day.max=dates[dates.length-1]
day.value=dataset.days[now.slice(0,10)]?now.slice(0,10):''
hours.forEach(h=>hour.add(new Option(h+':00',h)))
hour.value=now.slice(11,13)
function render(){
  const date=day.value, label=dataset.days[date]
  const rows=hours.map(h=>{
    const issued=dataset.issued[date+' '+h]
    const data=issued||dataset.refs[label]?.[Number(h)]
    if(!data)return null
    const [scope,...values]=data
    return {issued:!!issued,scope,values,n:values.reduce((a,b)=>a+b,0)}
  })
  const r=rows[Number(hour.value)]
  el('tag').textContent=!r?'Unavailable':r.issued?'Midnight forecast':'Reference estimate'
  el('total').textContent=r?r.n.toLocaleString('en-US'):'—'
  el('when').textContent=(label||'Choose an available date')+' · '+hour.value+':00'
  el('note').textContent=!r?'No estimate for this hour. Choose a date from '+day.min+' to '+day.max+'.':r.issued?'Forecast issued at 00:00 HKT for '+date+'.':'No day-specific forecast. Average of '+r.scope+' comparable days from the model archive. Opening hours may differ.'
  el('slide').value=hour.value
  const options=rows.map((v,i)=>v&&i>=10&&i<=19&&v.scope!=='lg1_only_confirmed'?{...v,i}:null).filter(Boolean)
  const quiet=options.sort((a,b)=>a.n-b.n)[0]
  el('quiet').hidden=options.length!==10||!options.every(x=>x.issued===quiet.issued)
  el('quiet').textContent=quiet?'Lowest estimate from 10:00 to 19:00 · '+hours[quiet.i]+':00 ('+quiet.n+')':''
  el('quiet').onclick=()=>{hour.value=hours[quiet.i];render()}
  const max=Math.max(1,...rows.map(x=>x?.n||0))
  el('plot').replaceChildren(...rows.map((x,i)=>{
    const b=document.createElement('button'),bar=document.createElement('i')
    b.setAttribute('aria-label',hours[i]+':00 · '+(x?x.n+' people'+(x.issued?' (forecast)':' (ref.)'):'Unavailable'))
    b.setAttribute('aria-pressed',hours[i]===hour.value)
    b.disabled=!x
    bar.style.height=x?Math.max(1,x.n/max*95)+'%':'0'
    b.append(bar)
    b.onclick=()=>{hour.value=hours[i];render();el('plot').children[i].focus({preventScroll:true})}
    return b
  }))
  el('list').replaceChildren()
  el('caption').textContent=!r?'No floor data available':r?.scope==='lg1_only_confirmed'?'LG1 only · confirmed':'Share of estimated visitors'
  const dow=new Date(date+'T00:00:00Z').getUTCDay()
  const open=dow===0?10:dow===6?9:8
  const close=dow===0||dow===6?21:23
  if(r&&!r.issued&&(Number(hour.value)<open||Number(hour.value)>=close)){
    el('caption').textContent='Outside standard hours. Check whether only LG1 is open.'
    return
  }
  if(r)r.values.forEach((n,i)=>{
    const item=document.createElement('div')
    item.className='floor'
    const share=r.n?100*n/r.n:0
    item.innerHTML='<span>'+['1F','G/F','LG1','LG3','LG4'][i]+'</span><div class="track"><div style="width:'+share+'%"></div></div><small>'+Math.round(share)+'%</small><b>'+n+'</b>'
    el('list').append(item)
  })
}
el('axis').innerHTML=hours.filter(h=>h%4===0).map(h=>'<span>'+h+':00</span>').join('')
el('about').onclick=()=>el('info').showModal()
el('slide').oninput=e=>{hour.value=hours[e.target.value];render()}
for(const [i,name] of ['today','tomorrow'].entries()){
  const target=new Date(Date.parse(now)+86400000*i).toISOString().slice(0,10)
  el(name).disabled=!dataset.days[target]
  el(name).onclick=()=>{day.value=target;render()}
}
day.onchange=hour.onchange=render
render()
