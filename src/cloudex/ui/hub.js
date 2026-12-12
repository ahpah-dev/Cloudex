"use strict";

// Hub requests never include the chat, its attachments or inference settings.
async function hubCall(action, data={}, signal){
  const res=await fetch("/hub",{method:"POST", signal,
    headers:{"Content-Type":"application/json","X-Cloudex":"1"},
    body:JSON.stringify({action,...data})});
  if(!res.ok) throw Error("Restart Cloudex to connect to the Model Hub.");
  const result=await res.json();
  if(result.error) throw Error(result.error);
  return result;
}

const hub=$("#hub");
const labels={llama:"Llama",qwen2:"Qwen2",qwen3:"Qwen3",gguf:"GGUF"};
const ggufShortcuts=[
 ["Qwen4 35B A3B","Qwen4-35B-A3B"],["Inkling 2 Mini","Inkling-2-Mini"],
 ["GPT-OSS 20B","gpt-oss-20b"],["Mixtral","Mixtral"],["Uncensored","uncensored"],["Abliterated","abliterated"]
];
const compact=n=>Intl.NumberFormat("en",{notation:"compact",maximumFractionDigits:1}).format(n);
const bytes=n=>n>=1e9?(n/1e9).toFixed(2)+" GB":(n/1e6).toFixed(1)+" MB";
const sameTransfer=m=>transfer.id===m.id && transfer.revision===m.revision &&
  (m.family==="gguf")===Boolean(transfer.variant);
const localName=m=>m.local || (transfer.state==="complete" && sameTransfer(m));
let transfer={state:"idle"},hubResults=[],nextCursor="",searchID=0,searchTimer,searchRequest,pollTimer;

hub.innerHTML=`
  <div class="hubtop">
    <button id="backChat">${icon("back")} Back to chat</button>
    <span id="hubNet">Hugging Face</span>
  </div>
  <div class="catalog">
   <div class="hubwrap">
    <div class="hubTitle">
      <div><h1>Model Hub</h1><p>Find a model on Hugging Face and run it locally.</p></div>
      <button id="myModels">${icon("box")} My models</button>
    </div>
    <div class="hubsearch">
      ${icon("search")}<input type="search" id="hubQuery" maxlength="200" placeholder="Search models, publishers or paste a Hugging Face link" aria-label="Search Hugging Face">
      <button id="hubRefresh" title="Refresh results">Search</button>
    </div>
    <div class="filters">
     <select id="hubFamily" aria-label="Model family"><option value="">Cloudex families</option><option value="gguf">GGUF · llama.cpp</option><option value="llama">Llama</option><option value="qwen2">Qwen2</option><option value="qwen3">Qwen3</option><option value="all">All text Safetensors</option></select>
     <select id="hubSort" aria-label="Sort models"><option value="downloads">Most downloaded</option><option value="trendingScore">Trending</option><option value="lastModified">Recently updated</option><option value="likes">Most liked</option></select>
     <span id="hubCount" aria-live="polite"></span>
    </div>
    <div id="ggufShortcuts"><span>Explore GGUF</span></div>
    <div id="cards"></div>
    <div id="hubNote" role="status"></div>
    <button id="hubMore" hidden>Show more models</button>
    <p class="disclosure">Searches go to Hugging Face. Chats and inference stay local. Public, ungated GGUF and Safetensors checkpoints can be downloaded. GGUF support depends on your llama.cpp build.</p>
   </div>
  </div>
  <div id="transfer" role="status" hidden></div>`;

function closeHub(){
 hub.hidden=true;
 document.body.classList.remove("browsing");
 $("#browseHub").classList.remove("current");
}
function openHub(){
 const first=hub.hidden;
 hub.hidden=false;document.body.classList.add("browsing");
 $("#browseHub").classList.add("current");
 if(mobile())document.body.classList.add("folded");
 if(first){findModels();watchDownload();}
 $("#hubQuery").focus();
}
$("#browseHub").onclick=openHub;
$("#backChat").onclick=()=>{closeHub();input.focus();};
$("#myModels").onclick=()=>openPanel("models");
for(const [label,query] of ggufShortcuts){
 const button=node("button",label);
 button.dataset.query=query;
 button.title="Search GGUF repositories for "+query;
 button.onclick=()=>{
   $("#hubFamily").value="gguf";
   $("#hubQuery").value=button.getAttribute("aria-pressed")==="true"?"":query;
   findModels();
 };
 $("#ggufShortcuts").append(button);
}
function searchTypedQuery(){
 const query=$("#hubQuery").value.trim();
 if(!$("#hubFamily").value && /gguf|inkling|qwen4|gpt[- ]oss|mixtral|uncensored|abliterated/i.test(query)){
   $("#hubFamily").value="gguf";
 }
 findModels();
}
$("#hubQuery").oninput=()=>{
 clearTimeout(searchTimer);searchRequest?.abort();
 searchTimer=setTimeout(searchTypedQuery,400);
};
$("#hubQuery").onkeydown=e=>{if(e.key==="Enter")searchTypedQuery();};
$("#hubRefresh").onclick=searchTypedQuery;
$("#hubSort").onchange=$("#hubFamily").onchange=()=>findModels();
$("#hubMore").onclick=()=>findModels(true);

async function findModels(more=false){
 clearTimeout(searchTimer);
 searchRequest?.abort();
 searchRequest=new AbortController();
 const id=++searchID;
 const query=$("#hubQuery").value.trim(),family=$("#hubFamily").value;
 for(const button of document.querySelectorAll("#ggufShortcuts button")){
   button.setAttribute("aria-pressed",String(family==="gguf" && button.dataset.query.toLowerCase()===query.toLowerCase()));
 }
 const note=$("#hubNote");
 $("#hubMore").hidden=true;
 note.replaceChildren(node("span","Searching Hugging Face","busy"));
 if(!more){
   hubResults=[];nextCursor="";$("#cards").replaceChildren();$("#hubCount").textContent="";
   $(".catalog").scrollTop=0;
 }
 try{
   const result=await hubCall("search",{
     query,family,
     sort:$("#hubSort").value,cursor:nextCursor
   },searchRequest.signal);
   if(id!==searchID)return;
   $("#hubNet").textContent="Live · Hugging Face";$("#hubNet").className="online";
   const seen=new Set(hubResults.map(m=>m.id));
   hubResults.push(...result.items.filter(m=>!seen.has(m.id)));
   nextCursor=result.cursor;
   $("#hubMore").hidden=!nextCursor;
   note.textContent=hubResults.length?"":"No matches in this batch. Try another search or switch the model family.";
   drawCards();
 }catch(err){
   if(id!==searchID||err.name==="AbortError")return;
   $("#hubNet").textContent="Connection error";$("#hubNet").className="";
   note.textContent=err.message;
   $("#hubMore").hidden=!nextCursor;
 }
}

function drawCards(){
 const grid=$("#cards");grid.replaceChildren();
 $("#hubCount").textContent=hubResults.length+" shown";
 for(const m of hubResults){
   const card=node("button",null,m.family==="gguf"?"modelCard ggufCard":"modelCard");
   const [author,title]=m.id.split("/");
   const top=node("span",null,"publisher"),brand=node("span",author.slice(0,1).toUpperCase(),"publisherIcon "+m.family);
   top.append(brand,node("span",author,"publisherName"));
   const installed=localName(m);
   const status=transfer.state==="running"&&sameTransfer(m)?"Downloading":installed?"Installed":m.gated?"Gated":!m.family?"View only":"";
   if(status)top.append(node("span",status,"tag"+(installed?" installed":"")));
   const tags=node("span",null,"tags");
   if(m.family)tags.append(node("span",labels[m.family],"family"));
   if(m.family==="gguf"){
     tags.append(node("span",m.architecture||"llama.cpp"));
   }else if(m.params)tags.append(node("span",compact(m.params)+" params"));
   if(!m.params&&!m.family)tags.append(node("span","Safetensors"));
   const footer=node("span",null,"popularity");
   footer.innerHTML=icon("download");footer.append(compact(m.downloads||0));
   footer.insertAdjacentHTML("beforeend",icon("heart"));footer.append(compact(m.likes||0));
   const arrow=node("span");arrow.innerHTML=icon("back");footer.append(arrow);
   card.append(top,node("strong",title),tags,footer);
   card.title=m.id;card.onclick=()=>inspectModel(m);grid.append(card);
 }
}

function useModel(name){
 if(task){notify("Wait for your current task before switching models.",true);return;}
 settings.model=name;settings.adapter="";save();display();
 selectChat(null);
}
function modelLink(m){
 const link=node("a","Model card");
 link.href="https://huggingface.co/"+m.id;
 link.target="_blank";link.rel="noreferrer noopener";link.insertAdjacentHTML("beforeend",icon("external"));
 return link;
}
function variantTitle(file){
 const base=file.name.split("/").pop().replace(/(?:-\d{5}-of-\d{5})?\.gguf$/i,"");
 const match=base.match(/(?:^|-)((?:(?:UD|AD)-)?(?:[IT]?Q\d[\w.-]*|BF16|F16|F32))$/i);
 const parts=[match?.[1]||base,bytes(file.bytes)];
 if(file.count>1)parts.push(file.count+" parts");
 if(file.local)parts.push("Installed");
 return parts.join(" · ");
}
function installOptions(m,result,origin){
 const gguf=m.family==="gguf";
 const variants=gguf?[...result.variants]:[result];
 if(!variants.length)return notify("No complete GGUF checkpoints found in this repository.",true);
 let picker,filename;
 if(gguf){
   variants.sort((a,b)=>Number(Boolean(b.local))-Number(Boolean(a.local)) || a.bytes-b.bytes);
   const label=node("label","Quantization","variantPick");
   picker=node("select");picker.id="ggufVariant";
   for(const file of variants)picker.add(new Option(variantTitle(file),file.name));
   filename=node("small");
   label.append(picker,filename);
   content.append(label,node("p","Smaller files usually use less memory. Leave room for context and the runtime. Check the model card for llama.cpp requirements."));
 }else if(!result.local){
   content.append(node("p","Review the publisher and license before downloading. Disk size differs from the memory needed to run the model."));
 }
 const actions=node("div",null,"row");
 const cancel=node("button","Cancel"),go=node("button",null,"primary");
 cancel.onclick=()=>dialog.close();
 actions.append(cancel,go);content.append(actions);
 function renderVariant(){
   const variant=variants[picker?.selectedIndex??0];
   if(gguf)filename.textContent=variant.name;
   notify("");
   go.disabled=false;
   if(variant.local){
     m.local=variant.local;drawCards();
     go.textContent="Start chat";
     go.onclick=()=>useModel(variant.local);
     return notify("Already installed on this PC.");
   }
   go.textContent="Download "+bytes(variant.bytes);
   go.disabled=true;
   if(variant.bytes+67108864>result.free)return notify("Not enough free disk space for this download.",true);
   if(transfer.state==="running")return notify("Finish or cancel the current download first.");
   if(gguf && result.vram!=null && variant.bytes>result.ram+result.vram){
     notify("Larger than currently available RAM and GPU memory combined. Loading may be slow or fail.");
   }
   go.disabled=false;
   go.onclick=async()=>{
     go.disabled=true;
     if(picker)picker.disabled=true;
     try{
       const data={id:m.id,revision:m.revision};
       if(gguf)Object.assign(data,{format:"gguf",variant:variant.name});
       dismissed="";transfer=await hubCall("download",data);
       if(panel===origin && actions.isConnected)dialog.close();
       drawCards();drawTransfer();watchDownload();
     }catch(err){
       go.disabled=false;
       if(picker)picker.disabled=false;
       if(panel===origin && actions.isConnected)fail(err);
     }
   };
 }
 if(picker)picker.onchange=renderVariant;
 renderVariant();
}
async function inspectModel(m){
 panel="hub/"+m.id;
 const origin=panel;
 content.replaceChildren();notify("");
 $("h2").textContent="Model details";
 const head=node("div",null,"modelDetail");
 head.append(node("strong",m.id),modelLink(m));
 const spec=node("dl",null,"hubSpec");
 function add(label,value){spec.append(node("dt",label),node("dd",value));}
 const gguf=m.family==="gguf";
 if(gguf){
   add("Format","GGUF");
   if(m.architecture)add("Architecture",m.architecture);
 }else{
   add("Architecture",labels[m.family]||"Other");
   add("Parameters",m.params?compact(m.params):"Unknown");
 }
 add("License",m.license);add("Updated",m.updated);
 content.append(head,spec);
 dialog.showModal();
 if(m.gated||!m.family){
   notify(m.gated?"This model requires access on Hugging Face.":"This architecture needs a compatible GGUF checkpoint. Try the GGUF filter.");
   return;
 }
 feedback.replaceChildren(node("span","Checking configuration and files","busy"));
 try{
   const data={id:m.id,revision:m.revision};
   if(gguf)data.format="gguf";
   const result=await hubCall("inspect",data);
   if(!dialog.open||origin!==panel||!head.isConnected)return;
   notify("");
   if(!gguf&&!result.local)add("Download",bytes(result.bytes)+" · "+result.count+" files");
   if(result.free!=null)add("Free disk space",bytes(result.free));
   if(result.ram!=null)add("Available RAM",bytes(result.ram));
   if(result.vram!=null)add("Free GPU memory",bytes(result.vram));
   add("Revision",m.revision.slice(0,10));
   installOptions(m,result,origin);
 }catch(err){if(origin===panel&&head.isConnected)fail(err);}
}

function drawTransfer(){
 const bar=$("#transfer"), job=transfer;
 $("#hubDot").hidden=job.state!=="running";
 bar.hidden=job.state==="idle"||job.state==="cancelled"||job.id===dismissed;
 if(bar.hidden)return;
 bar.replaceChildren();
 const text=node("div");text.append(node("b",job.id));bar.append(text);
 if(job.state==="running"){
   const progress=node("progress");
   if(job.total){progress.max=job.total;progress.value=job.received;}
   text.append(progress,node("small",job.total?Math.floor(100*job.received/job.total)+"% · "+bytes(job.received)+" of "+bytes(job.total)+" · "+job.file:job.file));
   const stop=node("button","Cancel");bar.append(stop);
   stop.onclick=async()=>{stop.disabled=true;stop.textContent="Cancelling…";await hubCall("cancel",{id:job.id});};
 }else{
   text.append(node("small",job.error||"Verified and installed"));
   if(job.state==="complete"){
     const use=node("button","Start chat","primary");use.onclick=()=>useModel(job.local);
     use.disabled=!!task;bar.append(use);
   }
   const dismiss=node("button",null,"icon");dismiss.innerHTML=icon("x");dismiss.title="Dismiss";
   dismiss.onclick=()=>{dismissed=job.id;drawTransfer();};bar.append(dismiss);
 }
}
let dismissed="";
async function watchDownload(){
 clearTimeout(pollTimer);
 try{
  const previous=transfer;
  transfer=await hubCall("status");
  if(transfer.state==="running")dismissed="";
  if(transfer.state!==previous.state||transfer.id!==previous.id){
    if(transfer.state==="complete"){
      await refresh();
      for(const m of hubResults)if(sameTransfer(m))m.local=transfer.local;
    }
    drawCards();
  }
  drawTransfer();
 }catch(err){$("#hubNote").textContent=err.message;}
 if(transfer.state==="running")pollTimer=setTimeout(watchDownload,650);
}
