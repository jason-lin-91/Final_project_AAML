#!/usr/bin/env python3
"""Generate a self-contained, offline comparison of successful mock runs."""
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
with (root/'by-sample.csv').open() as f:
    rows = [[r['config']]+[int(r[k]) for k in (
        'sample', 'macs', 'device_bytes', 'tensor_bytes', 'commands', 'pack_bytes'
    )] for r in csv.DictReader(f)]
template = """<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AAML · GEMM 工作量比較</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:4vw 5vw;max-width:1170px;color:#1b3437;
background:#f6f8f5;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(26px,4vw,40px);line-height:1.25;margin:8px 0}header{color:#126459;font-weight:700}
h2{font-size:20px;margin-top:28px}p{margin:.55em 0 1em}small,footer{color:#4d6365}
section{padding:18px 22px;background:white;border:1px solid #cedad6;border-radius:12px;margin:22px 0}
label{display:inline-block;margin:3px 22px 3px 0;font-weight:600}
select{font:inherit;padding:6px 12px;border:1px solid #8da29d;border-radius:6px;background:white;color:inherit}
strong{color:#006751}article{font-size:18px;margin-top:16px}div.wrap{overflow:auto}
table{border-collapse:collapse;min-width:690px;width:100%;font-size:15px}th,td{text-align:right;
padding:10px;border-bottom:1px solid #dce5df;white-space:nowrap}th:first-child,td:first-child{text-align:left}
td.bar{width:27%}td.bar span{display:block;height:7px;margin-top:3px;background:#117467}
td.bar+td.bar span{background:#446baf}tr[data-hl]{background:#e9f2ee}
a{color:#075e5c;text-underline-offset:3px}button{color:#075e5c;font:inherit;cursor:pointer;padding:0;
border:0;background:transparent;text-decoration:underline;text-underline-offset:3px}
@media(max-width:600px){section{padding:12px}label,select{display:block;width:100%}}
</style>
<header>AAML ／ BERT-MEDIUM &nbsp; · &nbsp; SOFTWARE MOCK</header>
<h1>GEMM 少算多少，要多搬多少？</h1>
<p>比較 50 個 FC 和 16 個 BMM。每個候選都對原版逐 byte 驗證。運算和資料量越小越好，實機速度待板測。</p>
<section>
<label>輸入 <select id="cases"><option value="public">公開五筆合計</option>
<option value="full">全部 25 筆合計</option></select></label>
<label>基準 <select id="base"></select></label><label>候選 <select id="pick"></select></label>
<article id="note" aria-live="polite"></article></section>
<h2>取捨一覽</h2>
<p>按設定名稱切換候選。資料總量包含 mock 對外讀寫與 CPU 打包、轉置、後處理、複製和驗證讀回。1 MB 等於一百萬 bytes。</p>
<div class="wrap"><table><thead><tr><th>設定</th><th>乘加量（十億）</th><th>資料總量 MB</th>
<th>其中打包 MB</th><th>命令數</th></tr></thead><tbody id="rows"></tbody></table></div>
<section><h2 style="margin:0">為什麼只算一部分，搬運量反而會上升？</h2>
<p>只有一整組列在同一個 K 位置都等於量化零，才能一起跳過對應權重。分組越細，越容易找到全零位置，也越常需要重排權重。比較 sprint（125 列）與 group64、group32、group16，就能看到代價。</p>
<p>balanced 使用 64×64 輸出區塊、輸入與權重重用、QKV 共用及 BMM 直接讀。sprint 額外做整組跳零。all 用 32×32 並優先串接 FFN，因此不做整組跳零。</p></section>
<footer>數字來自 <a href="by-sample.csv">逐筆記帳</a>。未計入描述表、索引、快取、AXI 對齊或等待。
<a href="account.csv">所有組合</a> · <a href="../PAPERS.md">論文筆記</a> · <a href="../README.md">開關與驗收</a></footer>
<script>
const data=__DATA__;
const id=k=>document.getElementById(k);
const names=['int8','tile64','balanced','sprint','group64','group32','group16','all'];
for(const name of new Set(data.map(r=>r[0])))for(const el of ['base','pick'])
 id(el).add(new Option(name,name));
for(let s=0;s<5;s++)id('cases').add(new Option('公開 #'+s,s));
id('base').value='int8';id('pick').value='group64';
function refresh(){
 const mode=id('cases').value,base=id('base').value,pick=id('pick').value;
 const table={};
 for(const [name,i,...vals] of data){
  if(mode==='public'?i>=5:mode!=='full'&&+mode!==i)continue;
  const t=table[name]??=vals.map(()=>0);
  vals.forEach((v,k)=>t[k]+=v);
 }
 const [m,d,b]=table[pick],ref=table[base];
 const delta=(v,r)=>v===r?'相同':(v<r?'減少 ':'增加 ')+Math.abs(100*(v/r-1)).toFixed(2)+'%';
 id('note').innerHTML='<strong>'+pick+'</strong> 相對 '+base+'，乘加量<strong>'+delta(m,ref[0])+
 '</strong>，資料總量<strong>'+delta(b,ref[2])+'</strong>。<br><small>其中 mock 對外讀寫為 '+
 (d/1e6).toFixed(2)+' MB，另外計入 '+((b-d)/1e6).toFixed(2)+' MB。</small>';
 const shown=[...new Set([...names,base,pick])];
 const max=k=>Math.max(...shown.map(n=>table[n][k]));
 const bar=(v,k,scale)=>'<td class="bar">'+(v/scale).toFixed(k===0?3:2)+
 '<span style="width:'+100*v/max(k)+'%"></span></td>';
 id('rows').innerHTML=shown.map(n=>{
  const [mac,dev,total,cmd,pack]=table[n];
  return '<tr'+(n===pick?' data-hl':'')+'><td><button>'+n+'</button></td>'+bar(mac,0,1e9)+
  bar(total,2,1e6)+'<td>'+(pack/1e6).toFixed(2)+'</td><td>'+cmd.toLocaleString('en-US')+'</td></tr>';
 }).join('');
}
id('rows').onclick=e=>{if(e.target.tagName==='BUTTON'){id('pick').value=e.target.textContent;refresh()}};
for(const k of ['cases','base','pick'])id(k).onchange=refresh;
refresh();
</script></html>
"""
(root/'compare.html').write_text(template.replace('__DATA__', json.dumps(rows, separators=(',', ':'))))
