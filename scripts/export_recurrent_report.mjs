// Export the original report's own SVG rendering, without fetching any assets.
import assert from 'node:assert/strict';
import {spawn, execFileSync} from 'node:child_process';
import {mkdtempSync, readFileSync, writeFileSync, existsSync, mkdirSync, rmSync, copyFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve, dirname, join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const src=resolve(process.argv[2]), dest=dirname(src), stem='research-results-20261206';
const html=readFileSync(src,'utf8'), stage=mkdtempSync(join(tmpdir(),'loop-figures-')), prof=mkdtempSync(join(tmpdir(),'loop-browser-'));
const titles={a800:'A800 固定批',h800:'H800 固定批',topn:'LoopFill Top-N',pack:'PackLoop 调度对照',forest:'Huginn 组合原型'};
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const browser=spawn(process.env.CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless','--disable-extensions','--disable-background-networking','--no-first-run','--remote-debugging-port=0',`--user-data-dir=${prof}`,'about:blank'],{stdio:'ignore'});
try {
  for(let i=0;i<150&&!existsSync(join(prof,'DevToolsActivePort'));i++)await sleep(100);
  const port=readFileSync(join(prof,'DevToolsActivePort'),'utf8').split('\n')[0];
  const tab=(await(await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(x=>x.type==='page');
  const ws=new WebSocket(tab.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
  let seq=0;const pending=new Map(),remote=[];
  ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const [ok,err]=pending.get(d.id);pending.delete(d.id);d.error?err(Error(d.error.message)):ok(d.result)}
    if(d.method==='Network.requestWillBeSent'&&/^https?:/.test(d.params.request.url))remote.push(d.params.request.url)};
  const call=(method,params={})=>new Promise((r,j)=>{pending.set(++seq,[r,j]);ws.send(JSON.stringify({id:seq,method,params}))});
  async function evaluate(expression){const d=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(d.exceptionDetails)throw Error(d.exceptionDetails.exception?.description||d.exceptionDetails.text);return d.result.value}
  await call('Network.enable');await call('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:0,uploadThroughput:0});
  await call('Emulation.setDeviceMetricsOverride',{width:1320,height:960,deviceScaleFactor:1,mobile:false});
  await call('Page.navigate',{url:pathToFileURL(src).href});
  for(let i=0;i<100&&!await evaluate("document.querySelectorAll('.explore svg circle').length>0");i++)await sleep(50);
  const plan=await evaluate(`Array.from(document.querySelectorAll('.explore')).flatMap(e=>Array.from(e.querySelector('.panel').options,p=>Array.from(e.querySelector('.metric').options,m=>({section:e.closest('section').id,panel:p.value,metric:m.value,label:m.textContent}))).flat())`);
  assert.equal(plan.length,100);
  const gallery={},index=[];
  // Executed inside the offline page so typography and plotting logic are shared.
  async function snapshot({section,panel,metric}){
    const e=document.getElementById(section).querySelector('.explore');
    for(const [k,v] of [['.panel',panel],['.metric',metric]]){const el=e.querySelector(k);el.value=v;el.dispatchEvent(new Event('change'))}
    const checks=[...e.querySelectorAll('.legend input')];checks.forEach(c=>c.checked=true);e.querySelector('.legend').dispatchEvent(new Event('change'));
    const svg=e.querySelector('svg').cloneNode(true),{width:w,height:h}=svg.viewBox.baseVal;
    const items=checks.map(c=>[c.parentElement.textContent.trim(),c.parentElement.style.getPropertyValue('--col')]);
    const ns='http://www.w3.org/2000/svg';
    function elem(tag,attrs,text){const el=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));if(text)el.textContent=text;return el}
    let x=14,y=h+25;
    for(const [name,col] of items){const width=38+name.length*9;if(x+width>w-10){x=14;y+=26}svg.append(elem('path',{d:`M${x} ${y-4}h18`,stroke:col,'stroke-width':3}),elem('text',{x:x+24,y},name));x+=width}
    const warnings=[...new Set([...e.querySelectorAll('.notes li')].map(v=>v.textContent))];
    const height=y+(warnings.length?45:16);
    if(warnings.length)svg.append(elem('text',{x:14,y:y+27,fill:'#81571d'},'此面板有容量、成本或测量条件说明；详见报告与图表索引。'));
    svg.setAttribute('viewBox',`0 0 ${w} ${height}`);svg.setAttribute('width',w);svg.setAttribute('height',height);svg.removeAttribute('class');
    svg.prepend(elem('rect',{width:w,height,fill:'white'}),elem('style',{},'text{font:14px "PingFang SC","Microsoft YaHei",sans-serif;fill:#364541}'));
    const code=new XMLSerializer().serializeToString(svg),url=URL.createObjectURL(new Blob([code],{type:'image/svg+xml'}));
    try{const img=new Image();img.src=url;await img.decode();const canvas=document.createElement('canvas');canvas.width=w*2;canvas.height=height*2;const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0,canvas.width,canvas.height);
      if(!svg.querySelector('circle')||!ctx.getImageData(0,0,1,1).data[3])throw Error('empty figure');return {code,png:canvas.toDataURL().split(',')[1],warnings};}finally{URL.revokeObjectURL(url)}
  }
  const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
  for(const [i,p] of plan.entries()){
    const {code,png,warnings}=await evaluate(`(${snapshot.toString()})(${JSON.stringify(p)})`);
    const name=`${String(i+1).padStart(3,'0')}-${p.section}-${p.metric}`,dir=`figures/${p.section}`;mkdirSync(join(stage,dir),{recursive:true});
    const svg=Buffer.from(code),raster=Buffer.from(png,'base64');writeFileSync(join(stage,dir,name+'.svg'),svg);writeFileSync(join(stage,dir,name+'.png'),raster);
    const caption=`${p.section==='h800'?'H800 PCIe':'A800-SXM4-80GB'} · ${titles[p.section]} · ${p.panel} · ${p.label}`;
    (gallery[p.section]??=[]).push(`<figure id="fig-${i+1}"><figcaption>${i+1}. ${esc(caption)}</figcaption><img loading="lazy" alt="${esc(caption)}" style="width:100%;height:auto" src="data:image/svg+xml;base64,${svg.toString('base64')}">${warnings.length?`<details><summary>测量说明</summary><ul>${warnings.map(v=>`<li>${esc(v)}</li>`).join('')}</ul></details>`:''}</figure>`);
    index.push({...p,caption,svg:`${dir}/${name}.svg`,png:`${dir}/${name}.png`,warnings});
  }
  const standalone=html.replace('<a href="#sources">','<a href="#atlas">静态全图册</a><a href="#sources">').replace('<section id="sources">',`<section id="atlas"><h2>静态全图册</h2><p>36 个面板，100 张图。统一显示全部方法、全 batch 和零起点。外部证据链接不是看图所需。</p>${Object.entries(gallery).map(([id,fig])=>`<details><summary>${titles[id]}（${fig.length} 张）</summary>${fig.join('')}</details>`).join('')}</section><section id="sources">`);
  const file=`${stem}-standalone.html`;writeFileSync(join(stage,file),standalone);
  writeFileSync(join(stage,'figure-index.json'),JSON.stringify(index,null,2));
  writeFileSync(join(stage,'index.html'),`<!doctype html><meta charset="utf-8"><title>图包目录</title><h1>图包目录</h1><a href="${file}">打开完整报告</a><ol>${index.map(r=>`<li>${esc(r.caption)} · <a href="${r.svg}">SVG</a> · <a href="${r.png}">PNG</a></li>`).join('')}</ol>`);
  await call('Page.navigate',{url:pathToFileURL(join(stage,file)).href});
  for(let i=0;i<100&&!await evaluate('!!document.querySelector("#atlas")');i++)await sleep(50);
  assert.equal(await evaluate(`(async()=>{const imgs=[...document.querySelectorAll('#atlas img')];await Promise.all(imgs.map(async img=>{const i=new Image();i.src=img.src;await i.decode();if(!i.naturalWidth)throw Error('missing static image')}));return imgs.length})()`),100);
  assert.equal(await evaluate("document.querySelectorAll('.explore svg').length"),5);assert.deepEqual(remote,[]);
  ws.close();
  const zip=join(stage,`${stem}-figure-pack.zip`);execFileSync('zip',['-q','-r',zip,file,'index.html','figure-index.json','figures'],{cwd:stage});execFileSync('unzip',['-tqq',zip]);
  copyFileSync(join(stage,file),join(dest,file));copyFileSync(zip,join(dest,`${stem}-figure-pack.zip`));
  console.log('Verified 100 SVG + PNG pairs and 5 interactive charts offline; ZIP SHA256',createHash('sha256').update(readFileSync(zip)).digest('hex'));
}finally{browser.kill();rmSync(stage,{recursive:true,force:true});browser.on('exit',()=>rmSync(prof,{recursive:true,force:true,maxRetries:5,retryDelay:100}));}
