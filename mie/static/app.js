const $=id=>document.getElementById(id);
const hdr=()=>({"Content-Type":"application/json",...($("token").value?{Authorization:"Bearer "+$("token").value}:{})});
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let selected=new Set(),allCount=0;
async function loadProviders(){
  const r=await fetch("/api/providers",{headers:hdr()});
  if(!r.ok){$("providers").textContent="Providers: "+r.status+" (enter token?)";return}
  const ps=await r.json();selected=new Set(ps.map(p=>p.name));allCount=ps.length;
  $("providers").innerHTML=ps.length?"":"<span class=bad>No providers configured - see .env.example</span>";
  ps.forEach(p=>{const l=document.createElement("label");
    l.innerHTML=`<input type=checkbox checked data-n="${esc(p.name)}"> ${esc(p.name)} <span class=meta>${esc(p.model)} ${p.available?'<span class=ok>●</span>':'<span class=bad>● '+esc(p.unavailable_reason||'')+'</span>'}</span>`;
    l.querySelector("input").onchange=e=>e.target.checked?selected.add(p.name):selected.delete(p.name);
    $("providers").append(l)});
}
$("token").onchange=loadProviders;
function showResult(d){
  if(d.conversation&&$("convo").checked)convoId=d.conversation.id;
  $("status").textContent="Attempted: "+d.attempted.join(", ")+(Object.keys(d.skipped).length?" | skipped: "+Object.entries(d.skipped).map(([k,v])=>k+" ("+v+")").join(", "):"")+(d.cache?" | cache: "+d.cache:"");
  renderFinal(d);
  d.results.forEach(x=>{const c=document.createElement("div");c.className="card"+(x.ok?"":" err");
    c.innerHTML=`<b>${esc(x.provider)}</b> <span class=meta>${esc(x.model)} · ${esc(x.latency_ms)}ms${x.usage.total_tokens?" · "+esc(x.usage.total_tokens)+" tok":""}</span><pre>${esc(x.ok?x.text:"["+x.error_kind+"] "+x.error)}</pre>`;
    $("out").append(c)});
}
function showError(d){$("status").textContent="Error: "+(typeof d.detail==="string"?d.detail:JSON.stringify(d.detail))+(d.findings?" ["+d.findings.map(f=>f.kind+" in "+f.where).join(", ")+"]":"")}
// Server-sent events: read the response body as it arrives and handle each "event:/data:" block.
let ctl=null,runId=null,convoId=null;
// Live text: one card per provider and role, filled with textContent (never innerHTML) as tokens arrive.
const live={};
function liveCard(d){
  const k=d.provider+"/"+d.role;
  if(!live[k]){const c=document.createElement("div");c.className="card live";const b=document.createElement("b");b.textContent=d.provider;
    const m=document.createElement("span");m.className="meta";m.textContent=" "+d.role+" (live)";const p=document.createElement("pre");
    c.append(b,m,p);$("out").append(c);live[k]=p}
  return live[k];
}
async function stopRun(){
  if(ctl)ctl.abort();
  if(runId)fetch("/api/chat/cancel",{method:"POST",headers:hdr(),body:JSON.stringify({request_id:runId})}).catch(()=>{});
}
$("stop").onclick=stopRun;
$("convo").onchange=()=>{$("newconvo").hidden=!$("convo").checked;if(!$("convo").checked)convoId=null};
$("newconvo").onclick=()=>{convoId=null;$("out").innerHTML="";$("final").innerHTML="";$("status").textContent="New conversation."};
async function streamChat(body){
  ctl=new AbortController();for(const k in live)delete live[k];
  const r=await fetch("/api/chat/stream",{method:"POST",headers:hdr(),body:JSON.stringify(body),signal:ctl.signal});
  if(!r.ok){showError(await r.json());return}
  const reader=r.body.getReader(),dec=new TextDecoder();let buf="",answered=0,failed=0;
  for(;;){
    const {value,done}=await reader.read();if(done)break;
    buf+=dec.decode(value,{stream:true});
    let i;while((i=buf.indexOf("\n\n"))>=0){
      const block=buf.slice(0,i);buf=buf.slice(i+2);
      const ev=(/^event: (.*)$/m.exec(block)||[])[1],data=JSON.parse((/^data: (.*)$/m.exec(block)||[])[1]||"{}");
      if(ev==="start")runId=data.request_id;
      else if(ev==="token")liveCard(data).textContent+=data.text;
      else if(ev==="status"&&data.state==="restarted"&&live[data.provider+"/"+data.role])live[data.provider+"/"+data.role].textContent="";
      else if(ev==="stage"&&data.ok)$("status").textContent=`Stage ${data.agent}${data.round!=null?" r"+data.round:""} done (${data.provider})`;
      else if(ev==="call"){data.ok?answered++:failed++;$("status").textContent=`Working… ${answered} answered${failed?", "+failed+" failed":""} (last: ${data.provider}, ${data.latency_ms} ms${data.ok?"":", "+data.error_kind})`}
      else if(ev==="done"){for(const k in live)live[k].parentNode.remove();showResult(data)}
    }
  }
}
$("prompt").addEventListener("keydown",e=>{if(e.key==="Enter"&&(e.ctrlKey||e.metaKey)&&!$("send").disabled){e.preventDefault();$("send").click()}});
$("send").onclick=async()=>{
  const prompt=$("prompt").value.trim();if(!prompt)return;
  $("send").disabled=true;$("send").setAttribute("aria-busy","true");$("stop").hidden=false;runId=null;$("status").textContent="Working…";$("out").innerHTML="";$("final").innerHTML="";
  const body={prompt,mode:$("mode").value,privacy:$("privacy").value,allow_sensitive:$("allowsens").checked,revise_when:$("revise").value,temperature:$("det").checked?0:undefined,providers:selected.size===allCount?undefined:[...selected]};
  body.max_tokens=Number($("maxtok").value);body.grow_on_truncation=$("grow").checked;
  if($("live").checked&&$("tokens").checked)body.stream_tokens=true;
  if($("convo").checked)body.conversation_id=convoId||"new";
  try{
    if($("live").checked){await streamChat(body)}
    else{
      const r=await fetch("/api/chat",{method:"POST",headers:hdr(),body:JSON.stringify(body)});
      const d=await r.json();
      if(!r.ok){showError(d);return}
      showResult(d);
    }
  }catch(e){$("status").textContent=e&&e.name==="AbortError"?"Stopped.":"Error: "+e}finally{$("send").disabled=false;$("send").removeAttribute("aria-busy");$("stop").hidden=true;ctl=null;runId=null;loadProviders()}
};
const li=a=>a&&a.length?"<ul>"+a.map(x=>"<li>"+esc(x)+"</li>").join("")+"</ul>":"<span class=meta> none</span>";
function renderWorkflow(w){
  if(!w)return "";
  let h=`<details open><summary>Workflow: ${esc(w.name)} · budget ${w.budget.used}/${w.budget.max_calls} calls${w.revised?" · <b>answer revised</b>":""}${w.converged?" · converged":""}${w.rounds_run!==undefined?" · "+w.rounds_run+" debate round(s)":""}</summary>`;
  h+="<ul>"+w.stages.map(s=>`<li><b>${esc(s.agent)}</b>${s.round!==null&&s.round!==undefined?" r"+s.round:""} → ${s.ok?esc(s.provider)+" <span class=meta>"+s.latency_ms+"ms</span>":'<span class=bad>'+esc(s.error||"failed")+'</span>'}${s.note?' <span class=warn>'+esc(s.note)+'</span>':''}</li>`).join("")+"</ul>";
  if(w.revision_reasons&&w.revision_reasons.length)h+="<div><b>"+(w.revision_blocked?"Concerns raised (answer NOT changed: policy '"+esc(w.revise_policy)+"' needs more than one opinion)":"Why it was revised")+"</b>"+li(w.revision_reasons)+"</div>";
  if(w.tool_checks&&w.tool_checks.length)h+="<div><b>Arithmetic checks (deterministic)</b>"+li(w.tool_checks.map(c=>c.expression+" = "+c.computed+" vs claimed "+c.claimed+" → "+(c.match===true?"OK":c.match===false?"MISMATCH":"unverifiable")))+"</div>";
  if(w.open_issues&&w.open_issues.length)h+="<div><b>Open issues</b>"+li(w.open_issues)+"</div>";
  (w.warnings||[]).forEach(x=>h+=`<div class=warn>⚠ ${esc(x)}</div>`);
  if(w.caveat)h+=`<div class=meta>${esc(w.caveat)}</div>`;
  return h+"</details>";
}
function renderFinal(d){
  const r=d.routing,c=d.consensus;let h="";
  if(c||d.answer){
    h+=`<div class="card final"><b>Final answer</b> <span class=meta>mode: ${esc(d.mode)}${d.requested_mode!==d.mode?" (requested "+esc(d.requested_mode)+")":""} · ${d.calls} provider calls${c&&c.method?" · method: "+esc(c.method)+(c.judge?" ("+esc(c.judge)+")":""):""}</span><pre>${esc(d.answer||"(no answer)")}</pre>`;
    if(c){
      if(c.agreement!==null)h+=`<div class=meta>Agreement ${(c.agreement*100).toFixed(0)}% - ${esc(c.agreement_note)}</div>`;
      (c.warnings||[]).forEach(w=>h+=`<div class=warn>⚠ ${esc(w)}</div>`);
      const L=c.labels||{},nm=a=>(a||[]).map(x=>L[x]||x).join(", ");
      h+="<details open><summary>Contradictions ("+c.contradictions.length+")</summary>"+(c.contradictions.length?c.contradictions.map(k=>`<div><b>${esc(k.topic)}</b> ${k.resolved?'<span class=ok>resolved</span>':'<span class=bad>unresolved</span>'}${k.positions.map(p=>`<div class=meta>${esc(nm(p.responses))}: ${esc(p.claim)}</div>`).join("")}<div>${esc(k.resolution)}</div></div>`).join(""):"<span class=meta> none reported</span>")+"</details>";
      h+="<details><summary>Unsupported claims ("+c.unsupported_claims.length+")</summary>"+li(c.unsupported_claims.map(u=>nm([u.response])+": "+u.claim))+"</details>";
      h+="<details><summary>Agreements</summary>"+li(c.agreements)+"</details><details open><summary>Open uncertainties</summary>"+li(c.uncertainties)+"</details>";
    }
    h+=renderWorkflow(d.workflow)+"</div>";
  }
  if(r)h+=`<details><summary class=meta>Routing: ${esc(r.profile.kinds.join("+"))}, ${esc(r.profile.complexity)} complexity, ~${r.profile.est_tokens} tokens</summary>${li(r.ranking.map(x=>x.provider+" score "+x.score+" ("+x.reasons.join(", ")+")").concat(Object.entries(r.excluded).map(([k,v])=>"excluded "+k+": "+v)))}</details>`;
  $("final").innerHTML=h;
}
async function loadDash(){
  const r=await fetch("/api/metrics?hours="+$("hours").value,{headers:hdr()});
  if(!r.ok){$("dashbody").textContent="Metrics unavailable ("+r.status+")";return}
  const m=await r.json(),pr=await (await fetch("/api/providers",{headers:hdr()})).json(),caps={};pr.forEach(p=>caps[p.name]=p);
  const row=a=>"<tr>"+a.map(x=>"<td>"+esc(String(x??"-"))+"</td>").join("")+"</tr>";
  const cap=(u,l)=>l?u+" / "+l:String(u);
  let h=`<div class=meta>${m.totals.runs} runs, ${m.totals.calls} provider calls · prompts/answers ${m.content_stored?"<b>stored</b>":"not stored (metadata only)"}</div>`;
  h+="<table><tr><th>Provider<th>Calls<th>Success<th>p50 ms<th>p95 ms<th>Tokens<th>Today (calls)<th>Today (tokens)<th>Errors<th>Status</tr>"+m.providers.map(p=>{const c=caps[p.provider]||{};return row([p.provider,p.calls,(p.success_rate*100).toFixed(0)+"%",p.p50_ms,p.p95_ms,p.tokens,cap(p.usage_today.calls_today,c.rpd_limit),cap(p.usage_today.tokens_today,c.tpd_limit),Object.entries(p.errors).map(([k,v])=>k+":"+v).join(" "),c.available===false?"unavailable: "+(c.unavailable_reason||""):"ok"])}).join("")+"</table>";
  h+="<table><tr><th>Mode<th>Requested<th>Runs<th>Answered<th>Avg calls<th>Avg ms</tr>"+m.modes.map(x=>row([x.mode,x.requested_mode,x.runs,x.answered,x.avg_calls,x.avg_latency_ms])).join("")+"</table>";
  const f=m.features,cs=m.cache||{};h+=`<div class=meta>Cache: ${cs.enabled?cs.entries+" entries, "+f.cache_hits+" hits, "+f.deduplicated+" shared in-flight":"off (MIE_CACHE_TTL)"} · Workflows: ${f.workflow_runs} runs, ${f.revised} revised, ${f.tool_mismatches} arithmetic mismatches caught · debates: ${f.debate_runs} (${f.converged} converged) · judged: ${f.judged}, heuristic fallbacks: ${f.heuristic_fallbacks}, judge was also a participant: ${f.judge_participant}</div>`;
  $("dashbody").innerHTML=h;
}
$("refresh").onclick=loadDash;$("hours").onchange=loadDash;$("dash").addEventListener("toggle",e=>{if(e.target.open)loadDash()});
$("purge").onclick=async()=>{
  if(!confirm("Permanently delete ALL stored run history and usage counters? This cannot be undone."))return;
  const r=await fetch("/api/purge",{method:"POST",headers:hdr(),body:JSON.stringify({all:true})});
  $("dstatus").textContent=r.ok?"History deleted.":"Failed ("+r.status+")";loadDash();
};
loadProviders();
