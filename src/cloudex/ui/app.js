"use strict";
const $ = selector => document.querySelector(selector);
const paths = {
 panel:"M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M9 3v18",
 plus:"M5 12h14M12 5v14", x:"M6 6l12 12M18 6 6 18",
 search:"M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0ZM16 16l5 5",
 box:"m12 2 9 5v10l-9 5-9-5V7l9-5ZM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5",
 train:"m12 2 10 5-10 5L2 7ZM2 12l10 5 10-5M2 17l10 5 10-5",
 activity:"M3 3v17h18M8 15V9m5 6V5m5 10v-4",
 gear:"m10 2-.6 2.3-2 .9-2.1-1.1-2.1 3.7 1.8 1.6v2.2l-2 1.3 1.8 4 2.3-.6 1.8 1.4L9 20l4.5.6.8-2.2 2-.9 2.2 1.1 2.4-3.6-1.7-1.7.2-2.3 1.9-1.2-1.7-4-2.3.6L15.5 5 15 2.4ZM15.3 11.3a3.3 3.3 0 1 1-6.6 0 3.3 3.3 0 0 1 6.6 0",
 gem:"M12 2 22 18H11l-4-7 5-9ZM2 18 7 10l5 8H2ZM7 10h10l-5 8",
 down:"m6 9 6 6 6-6",up:"M12 20V4M5 11l7-7 7 7",
 sliders:"M3 7h4m5 0h9M3 17h9m5 0h4M12 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0ZM17 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0Z",
 spark:"M10 4c1 6 2 7 8 8-6 1-7 2-8 8-1-6-2-7-8-8 6-1 7-2 8-8ZM19 2v6M16 5h6m-3 12v4m-2-2h4",
 pen:"m15 5 4 4M4 15 16 3q1-1 2 0l3 3q1 1 0 2L9 20l-6 1Z",
 code:"m7 6-5 6 5 6M17 6l5 6-5 6M14 4l-4 16",
 bulb:"M9 18c0-4-4-4-4-9a7 7 0 1 1 14 0c0 5-4 5-4 9ZM10 21h4",
 list:"M8 6h13M8 12h13M8 18h9M3 6h.5M3 12h.5M3 18h.5",
 shield:"m12 2 8 3v6q0 7-8 11-8-4-8-11V5ZM8 12l3 3 5-6",
 copy:"M9 9h12v12H9ZM15 5V3H3v12h2",
 stop:"M6 6h12v12H6Z",check:"m5 12 4 4L19 6",
};
function icon(name){
 return '<svg aria-hidden="true" viewBox="0 0 24 24"><path '+(name==="stop"?'fill="currentColor" ':'')+'d="'+paths[name]+'"/></svg>';
}
document.querySelectorAll("[data-icon]").forEach(el=>el.insertAdjacentHTML("afterbegin",icon(el.dataset.icon)));
const input=$("#prompt"), dialog=$("dialog"), log=$("#log"), content=$("#content"), feedback=$("#feedback");
const get=(key,fallback)=>JSON.parse(localStorage.getItem("cloudex."+key) || "null") ?? fallback;
const settings={model:"",device:"auto",weights:"auto",kv:"native",adapter:"",tokens:512,temperature:0.4,style:"Balanced",...get("settings",{})};
const chats=get("history",[]);
let active=null, task=null, attachment=null, info={models:[],adapters:[]}, panel="";
const styles={
 Balanced:["Natural answers for everyday questions",""],
 Concise:["Focus on the essential details","Be brief and answer directly."],
 Detailed:["Explain concepts with examples","Give a clear detailed answer with examples."],
 Creative:["Explore original ideas","Be imaginative and propose original ideas."]
};
const mobile=()=>matchMedia("(max-width:900px)").matches;
document.body.classList.toggle("folded",mobile());
function node(tag,text,cls){
 const el=document.createElement(tag);
 if(text!=null)el.textContent=text;
 if(cls)el.className=cls;
 return el;
}
function save(){
 try{
   localStorage.setItem("cloudex.settings",JSON.stringify(settings));
   localStorage.setItem("cloudex.history",JSON.stringify(chats));
 }catch{$("#notice").textContent="Storage full. Delete an older chat to save new messages.";}
}
function display(){
 $("#modelName").textContent=settings.model.replace(/-Instruct$/i,"").replace(/-(\d)/," · $1")||"Select model";
 $("#model").title=settings.model;
 $("#styleName").textContent=settings.style;
 const loaded=info.active && info.active[0]===settings.model && info.active[1]===settings.device &&
   info.active[2]===settings.weights && info.active[3]===settings.kv && info.active[4]===settings.adapter;
 $("#state").textContent=task && task.kind!=="chat"?"Working":loaded?"Local · "+info.active[5].toUpperCase():settings.model?"Local engine":"No model";
 $("#status").classList.toggle("wait",!settings.model || !!task);
 $("#send").innerHTML=icon(task?.kind==="chat"?"stop":"up");
 $("#send").title=task?.kind==="chat"?"Stop generating":"Send message";
 $("#send").classList.toggle("stop",task?.kind==="chat");
 $("#send").disabled=!!task && task.kind!=="chat";
}
async function refresh(){
 const r=await fetch("/info"); if(!r.ok)throw Error("Cloudex is unavailable.");
 info=await r.json();
 if(!info.models.includes(settings.model))settings.model=info.models[0]||"";
 if(!info.adapters.includes(settings.adapter))settings.adapter="";
 const name=info.name.split(/[ ._-]/)[0].slice(0,25);
 $("#user").textContent=info.name;
 $("#initial").textContent=name[0]?.toUpperCase()||"C";
 $("#hello").replaceChildren(", ",node("strong",name));
 display();
}
async function request(kind,data,onEvent){
 const controller=new AbortController();
 task={kind,controller};
 display();
 try{
   const result=await fetch("/"+kind,{method:"POST",headers:{"Content-Type":"application/json","X-Cloudex":"1"},
     body:JSON.stringify({...settings,...data}),signal:controller.signal});
   if(!result.ok)throw Error(result.status===413?"Input exceeds 8 MB.":"Cloudex request failed.");
   const reader=result.body.pipeThrough(new TextDecoderStream()).getReader();
   let partial="";
   for(;;){
     const {value,done}=await reader.read();
     if(done)break;
     const rows=(partial+value).split("\n");partial=rows.pop();
     for(const line of rows){
       const event=JSON.parse(line);
       if(event.error)throw Error(event.error);
       if(event.active)info.active=event.active;
       onEvent(event);
     }
   }
 } finally {
   task=null;display();refresh().catch(disconnected);
 }
}
function historyList(container,query=""){
 container.replaceChildren();
 for(const chat of chats){
   if(query && !chat.messages.some(m=>m.content.toLowerCase().includes(query.toLowerCase())))continue;
   const row=node("div",null,"entry"+(chat===active?" active":""));
   const open=node("button",chat.messages[0].content);
   open.title=open.textContent;
   open.onclick=()=>selectChat(chat);
   const remove=node("button",null,"icon");remove.innerHTML=icon("x");remove.title="Delete chat";
   remove.onclick=()=>{
     if(task||!confirm("Delete this chat from this device?"))return;
     chats.splice(chats.indexOf(chat),1);
     if(active===chat)selectChat(null);
     save();historyList($("#history"));if(dialog.open)historyList(container,query);
   };
   row.append(open,remove);container.append(row);
 }
 if(!container.childElementCount)container.append(node("div",query?"No matching chats":"No conversations yet","empty"));
}
function selectChat(chat){
 if(task?.kind==="chat")return;
 dialog.close();
 active=chat;log.replaceChildren();
 document.body.classList.toggle("talking",!!chat);
 chat?.messages.forEach(m=>message(m));
 historyList($("#history"));
 if(mobile())document.body.classList.add("folded");
 $("#notice").textContent="";input.value="";clearAttachment();resize();input.focus();
 log.scrollTop=log.scrollHeight;
}
function rich(text){
 const body=node("div");
 text.split("```").forEach((segment,i)=>{
   if(i%2){body.append(node("pre",segment.replace(/^[\w+-]*\n/,"").trimEnd()));return;}
   for(const s of segment.split(/(\*\*[^*]+\*\*|`[^`]+`)/g)){
     if(s.startsWith("**")&&s.endsWith("**"))body.append(node("strong",s.slice(2,-2)));
     else if(s.startsWith("`")&&s.endsWith("`"))body.append(node("code",s.slice(1,-1)));
     else body.append(s);
   }
 });
 return body;
}
function message(m){
 if(m.role==="user"){
   const bubble=node("div",m.content,"mine");
   if(m.file)bubble.append(node("small",m.file.name));
   log.append(bubble);return;
 }
 const row=node("div",null,"message"), img=node("img"),body=node("div",null,"answer");
 img.src="cloud.svg";img.alt="Cloudex";row.append(img,body);log.append(row);
 if(m.content)finish(body,m);
 return body;
}
function finish(body,m){
 const tools=node("div",null,"meta");
 const copy=node("button",null,"icon");copy.innerHTML=icon("copy");copy.title="Copy response";
 copy.onclick=async()=>{await navigator.clipboard.writeText(m.content);copy.innerHTML=icon("check");setTimeout(()=>copy.innerHTML=icon("copy"),1500);};
 tools.append(copy);
 if(m.stats)tools.append(m.stats.count+" tokens · "+m.stats.rate.toFixed(1)+" tok/s · "+m.stats.reused+" reused");
 body.replaceChildren(rich(m.content),tools);
}
function clearAttachment(){attachment=null;$("#filebar").hidden=true;$("#file").value="";}
$("#attach").onclick=()=>$("#file").click();
$("#remove").onclick=clearAttachment;
$("#file").onchange=async()=>{
 const file=$("#file").files[0];if(!file)return;
 if(file.size>100000){$("#notice").textContent="Use a text file smaller than 100 KB.";return;}
 attachment={name:file.name,text:await file.text()};
 $("#remove span").textContent=file.name;$("#filebar").hidden=false;
};
function resize(){input.style.height="auto";input.style.height=input.scrollHeight+"px";}
input.oninput=resize;
input.onkeydown=e=>{
 if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!task)$("#composer").requestSubmit();}
};
$("#composer").onsubmit=async e=>{
 e.preventDefault();
 if(task){if(task.kind==="chat")task.controller.abort();return;}
 if(!settings.model)return openPanel("models");
 const text=input.value.trim();if(!text)return input.focus();
 $("#notice").textContent="";
 if(!active)active={messages:[]};
 else chats.splice(chats.indexOf(active),1);
 chats.unshift(active);
 const user={role:"user",content:text,file:attachment};
 active.messages.push(user);
 message(user);historyList($("#history"));save();
 document.body.classList.add("talking");
 clearAttachment();input.value="";resize();
 const messages=active.messages.map(m=>({role:m.role,content:m.content+(m.file?"\n\n"+m.file.name+"\n"+m.file.text:"")}));
 const instruction=styles[settings.style][1];
 if(instruction)messages.unshift({role:"system",content:instruction});
 const reply={role:"assistant",content:""},body=message(reply);
 body.append(node("span","Starting","busy"));log.scrollTop=log.scrollHeight;
 try{
   await request("chat",{messages},event=>{
     const follow=log.scrollHeight-log.scrollTop-log.clientHeight<100;
     if(event.status)body.replaceChildren(node("span",event.status,"busy"));
     if(event.answer!==undefined){reply.content=event.answer;body.textContent=reply.content;}
     if(event.stats)reply.stats=event.stats;
     if(follow)log.scrollTop=log.scrollHeight;
   });
 }catch(err){$("#notice").textContent=err.name==="AbortError"?"Generation stopped.":err.message;}
 if(reply.content){
   active.messages.push(reply);finish(body,reply);save();
 }else{
   active.messages.pop();if(!active.messages.length){chats.shift();active=null;}
   const notice=$("#notice").textContent || "Empty response. Try another prompt.";
   selectChat(active);input.value=text;resize();$("#notice").textContent=notice;
   if(user.file){attachment=user.file;$("#filebar").hidden=false;$("#remove span").textContent=attachment.name;}
   save();
 }
 input.focus();
};
document.querySelectorAll("[data-prompt]").forEach(b=>b.onclick=()=>{input.value=b.dataset.prompt;resize();input.focus();});
document.querySelectorAll(".collapse,#shade").forEach(b=>b.onclick=()=>document.body.classList.toggle("folded"));
$("#new").onclick=()=>selectChat(null);
document.addEventListener("keydown",e=>{
 if(e.ctrlKey&&e.key.toLowerCase()==="k"){e.preventDefault();selectChat(null);}
});
const titles={style:"Response style",search:"Search chats",models:"Models",settings:"Inference settings",tune:"Fine-tuning",bench:"Benchmarks"};
function select(id,label,values,selected){
 const group=node("label",label),control=node("select");control.id=id;
 for(const [value,title] of values)control.add(new Option(title,value));
 control.value=selected;
 group.append(control);content.append(group);
 return control;
}
function row(...buttons){
 const bar=node("div",null,"row");
 for(const [label,handler,primary] of buttons){
   const b=node("button",label,primary?"primary":"");b.onclick=()=>handler(b);bar.append(b);
 }
 content.append(bar);
}
function notify(text,error=false){feedback.textContent=text;feedback.className=error?"error":"";}
function fail(err){notify(err.message,true);}
function stats(data){
 const table=node("table");
 for(const cells of [["Test","First token","Tokens/s","KV MiB"],...[["Baseline","dynamic"],["Cold","cold"],["Repeat","shared_prefix"]].map(([name,key])=>{
   const r=data[key];return [name,r.median_first_token_ms.toFixed(1)+" ms",r.overall_tokens_per_second.toFixed(1),(r.kv_buffer_bytes/1048576).toFixed(2)];
 })]){
   const tr=node("tr");for(const cell of cells)tr.append(node("td",cell));table.append(tr);
 }
 feedback.replaceChildren(table,node("small",data.cold.matches_dynamic&&data.shared_prefix.matches_dynamic?"Token IDs match the baseline.":"Outputs differ from the baseline."));
}
async function job(kind,extra={}){
 if(task)return notify("Wait for the current task to finish.",true);
 const startPanel=panel;
 try{
   await request(kind,extra,event=>{
     if(startPanel!==panel || !dialog.open)return;
     if(event.status)feedback.replaceChildren(node("span",event.status,"busy"));
     if(event.folder)notify("Add model folders here and click Refresh: "+event.folder);
     if(!event.done)return;
     if(kind==="unload")notify("Model unloaded.");
     if(kind==="load")notify("Ready on "+event.active[5].toUpperCase()+".");
     if(kind==="bench")stats(event.stats);
     if(kind==="train"){
       notify("Saved "+event.adapter+" · "+event.stats.steps+" steps · Final loss "+event.stats.epoch_loss.at(-1).toFixed(3)+". Select it in Models.");
     }
   });
 }catch(err){if(startPanel===panel)fail(err);}
}
function openPanel(kind){
 panel=kind;
 content.replaceChildren();notify("");$("h2").textContent=titles[kind];
 if(kind==="style"){
   for(const [key,[description]] of Object.entries(styles)){
     const button=node("button",key,"choice"+(settings.style===key?" active":""));
     button.append(node("small",description));
     button.onclick=()=>{settings.style=key;save();display();dialog.close();input.focus();};
     content.append(button);
   }
 }else if(kind==="search"){
   const query=node("input"),results=node("div");results.id="results";
   query.placeholder="Search messages";query.type="search";
   query.oninput=()=>historyList(results,query.value);query.oninput();
   content.append(query,results);
 }else if(kind==="models"){
   const model=select("modelChoice","Local model",info.models.map(m=>[m,m]),settings.model);
   const adapter=select("adapter","LoRA adapter",[["","None"],...info.adapters.map(a=>[a,a])],settings.adapter);
   model.onchange=()=>{adapter.value="";};
   const apply=()=>{settings.model=model.value;settings.adapter=adapter.value;save();display();};
   content.append(node("p","Add a Llama, Qwen2 or Qwen3 Safetensors folder with a tokenizer to models, then refresh the list."));
   row(["Open folder",()=>job("folder")],["Refresh",async()=>{await refresh();openPanel("models");}]);
   content.append(node("p", info.active?"In memory: "+info.active[0]+" · "+info.active[5].toUpperCase():"Models also load automatically on first use."));
   row(["Unload",()=>job("unload")],["Load model",()=>{if(!task&&model.value){apply();job("load");}},true]);
 }else if(kind==="settings"){
   const device=select("device","Device",[["auto","Auto · based on free VRAM"],["cpu","CPU"],["cuda","NVIDIA GPU · CUDA"]],settings.device);
   const weights=select("weights","Model weights",[["auto","Automatic"],["fp32","FP32"],["nf4","4-bit NF4 · CUDA + bitsandbytes"],["int8","8-bit · CUDA + bitsandbytes"]],settings.weights);
   const kv=select("kv","KV cache",[["native","Native precision"],["int8","INT8 · reduced memory"]],settings.kv);
   const tokens=select("tokens","Response limit",[64,128,256,512,1024,2048].map(n=>[n,n+" tokens"]),settings.tokens);
   const temperature=select("temperature","Temperature",[0,0.2,0.4,0.6,0.8,1].map(t=>[t,t===0?"0 · greedy":String(t)]),settings.temperature);
   row(["Save settings",()=>{
     if(task)return notify("Wait for the current task to finish.",true);
     Object.assign(settings,{device:device.value,weights:weights.value,kv:kv.value,tokens:+tokens.value,temperature:+temperature.value});
     display();save();dialog.close();
   },true]);
 }else if(kind==="tune"){
   content.append(node("p","Train a new LoRA adapter for "+(settings.model||"a selected model")+". Training unloads the current chat model."));
   const name=node("input");name.placeholder="New adapter name";name.maxLength=64;
   const data=node("input");data.type="file";data.accept=".jsonl";
   content.append(name,node("p","Select a JSONL file with prompt and completion strings on each line."),data,node("p",""));
   const epochs=select("epochs","Epochs",[1,2,3,5,10].map(n=>[n,n]),1);
   const rank=select("rank","Rank",[4,8,16,32].map(n=>[n,n]),8);
   row(["Train adapter",async()=>{
     const file=data.files[0];
     if(!file||!name.value.trim())return notify("Enter a name and select training data.",true);
     if(file.size>6000000)return notify("Use the CLI for datasets above 6 MB.",true);
     await job("train",{data:await file.text(),name:name.value,epochs:+epochs.value,rank:+rank.value});
   },true]);
 }else if(kind==="bench"){
   content.append(node("p","Compare standard Transformers caching, a cold run and a repeated prompt on "+(settings.model||"your model")+". Each path generates 16 tokens over three timed runs."));
   const sample=node("textarea");sample.rows=4;sample.value="Explain why the sky appears blue during the day and red at sunset.";
   content.append(sample,node("p",""));
   row(["Run benchmark",()=>job("bench",{prompt:sample.value}),true]);
 }
 if(!dialog.open)dialog.showModal();
}
document.querySelectorAll("[data-open]").forEach(b=>b.onclick=()=>openPanel(b.dataset.open));
$("#close").onclick=()=>dialog.close();
dialog.onclick=e=>{if(e.target===dialog && !dialog.matches(":hover"))dialog.close();};
function disconnected(){$("#state").textContent="Offline";$("#status").classList.add("wait");}
historyList($("#history"));display();
refresh().catch(disconnected);
setInterval(()=>refresh().catch(disconnected),15000);
