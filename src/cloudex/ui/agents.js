"use strict";

function agentStatus(){
 const indicator=$("#agentStatus");
 if(!indicator)return;
 indicator.classList.toggle("online",!!info.connected);
 indicator.textContent=info.connected?"API enabled · "+info.window.toLocaleString("en")+" context · "+info.calls+" requests":"API off";
 indicator.title=info.connected?info.active[0]:"Connecting enables a session key on this PC.";
 $("#disconnect").hidden=!info.connected;
}

function editorProfiles(container,key,windowSize){
 const url=location.origin+"/v1", output=Math.min(131072,Math.floor(windowSize/2));
 const profiles={
   generic:["OpenAI compatible","Use the base URL, session key and model ID in your local client. For Anthropic Messages, omit /v1 from the base URL."],
   vscode:["VS Code · Copilot Chat","Add a Custom Endpoint in Manage Language Models. Merge this entry into chatLanguageModels.json and provide the session key when prompted.",JSON.stringify({
     name:"Cloudex",vendor:"customendpoint",apiKey:"$"+"{input:cloudexApiKey}",apiType:"chat-completions",
     models:[{id:"cloudex",name:"Cloudex",url:url+"/chat/completions",toolCalling:true,vision:false,maxInputTokens:windowSize,maxOutputTokens:output}]
   },null,2)],
   continue:["Continue","Paste this entry under models in your local config.yaml. It contains your session key.",[
     "- name: Cloudex","  provider: openai","  model: cloudex","  apiBase: "+url,"  apiKey: "+JSON.stringify(key),
     "  roles: [chat, edit, apply]","  capabilities: [tool_use]","  defaultCompletionOptions:","    contextLength: "+windowSize,"    maxTokens: "+output
   ].join("\n")],
   zed:["Zed","Merge this entry into settings.json. Enter your session key in Zed’s provider settings.",JSON.stringify({
     language_models:{openai_compatible:{cloudex:{api_url:url,available_models:[{name:"cloudex",display_name:"Cloudex",max_tokens:windowSize,max_completion_tokens:output}]}}}
   },null,2)],
   extension:["Cline, Kilo & Roo Code","Choose OpenAI Compatible in the extension’s provider settings. Paste the base URL, key and model ID. Enable tool calling if requested."]
 };
 const picker=node("select");picker.setAttribute("aria-label","Editor profile");
 for(const [id,[title]] of Object.entries(profiles))picker.add(new Option(title,id));
 const help=node("p"),buttons=node("div",null,"copyDetails");
 function add(label,text){
   const b=node("button",label);b.insertAdjacentHTML("afterbegin",icon("copy"));
   b.onclick=async()=>{
     try{await navigator.clipboard.writeText(text);notify(label+" copied.");}
     catch{notify("Clipboard unavailable. Allow clipboard access for Studio.",true);}
   };
   buttons.append(b);
 }
 picker.onchange=()=>{
   const [,tip,config]=profiles[picker.value];help.textContent=tip;
   buttons.replaceChildren();
   if(config)add("Copy config",config);
   else{add(url,url);add("Model · cloudex","cloudex");}
   add("Session key",key);
 };
 picker.onchange();
 container.replaceChildren(picker,buttons,help);
}

async function agentPanel(){
 const models=Object.keys(info.gguf||{});
 if(!models.length){
   content.append(node("p","Coding agents need a tool-capable GGUF. Download one from the Model Hub, then return here."));
   row(["Browse GGUF",()=>{dialog.close();closeHub();$("#hubFamily").value="gguf";$("#hubQuery").value="";openHub();},true]);
   return;
 }
 const status=node("div",null,"agentBar"),indicator=node("span"),stop=node("button","Disconnect");
 indicator.id="agentStatus";stop.id="disconnect";
 status.append(indicator,stop);content.append(status);
 const preferred=info.connected?info.active[0]:isGGUF()?settings.model:models.find(m=>/qwen4/i.test(m))||models[0];
 const model=select("agentModel","Local model",models.map(m=>[m,ggufName(m)]),preferred);
 const field=node("label","Trusted project folder"),folder=node("input");
 folder.id="project";folder.spellcheck=false;field.append(folder);content.append(field);
 const grid=node("div",null,"agentGrid"),editors=node("details",null,"editors"),details=node("div");
 const title=node("summary","Editors & API access");
 editors.append(title,details);
 const enable=node("button","Enable & show connection details","choice");
 details.append(enable);
 content.append(grid,editors,node("small","Keep Studio open. Switching engines or disconnecting revokes the key. Agents can read project files and may use their own network services.","agentNote"));
 agentStatus();
 async function run(kind,agent){
   if(task)return notify("Wait for the current task to finish.",true);
   const project=folder.value.trim(),choice=model.value;
   if(agent&&!project)return notify("Enter a project folder.",true);
   notify(kind==="connect"?"Preparing local model…":"Disconnecting…");
   const controls=[...content.querySelectorAll("button,input,select")];
   for(const field of controls)field.disabled=true;
   try{
     await request(kind,{model:choice,adapter:"",agent:agent?.id,project},e=>{
       if(panel!=="agents"||!dialog.open)return;
       if(e.status)notify(e.status);
       if(!e.done)return;
       if(kind==="disconnect"){
         info.connected=false;details.replaceChildren(enable);notify("Session key revoked. Agent terminals remain open.");
       }else{
         info.connected=true;info.window=e.window;info.calls=info.calls||0;
         settings.model=choice;settings.adapter="";save();
         if(agent){
           localStorage.setItem("cloudex.project",JSON.stringify(project));
           notify(agent.name+" launched in "+(e.terminal||"a new terminal")+". Check for setup prompts there.");
         }else{
           editorProfiles(details,e.token,e.window);
           notify("Use this session key only with trusted local clients.");
           details.scrollIntoView({block:"nearest"});
         }
       }
       agentStatus();
     });
   }catch(err){if(panel==="agents")fail(err);}
   finally{for(const field of controls)field.disabled=false;}
 }
 stop.onclick=()=>run("disconnect");
 enable.onclick=()=>run("connect");
 model.onchange=()=>{details.replaceChildren(enable);notify(info.connected?"Connecting another model ends the current session.":"");};
 try{
   const r=await fetch("/agents",{method:"POST",headers:{"X-Cloudex":"1"},body:"{}"});
   if(!r.ok)throw Error("Agent list unavailable");
   const data=await r.json();
   folder.value=get("project",data.folder);
   const missing=[];
   for(const a of data.clients){
     if(!a.installed){missing.push(a.name);continue;}
     const b=node("button",null,"agentLaunch");
     const name=node("span",a.name);name.append(node("small","Connect"));
     b.append(name);b.insertAdjacentHTML("beforeend",icon("external"));
     b.title="Open "+a.name+" in Windows Terminal when available";
     b.dataset.agent=a.id;
     b.onclick=()=>run("connect",a);grid.append(b);
   }
   if(missing.length){
     const note=node("small","Not detected · "+missing.join(", "),"agentNote");
     note.title="Install the Windows CLI and restart Studio for one-click launch.";
     grid.after(note);
   }
   if(!grid.childElementCount)editors.open=true;
 }catch{
   if(panel!=="agents"||!grid.isConnected)return;
   notify("Could not detect clients. If you just updated Cloudex, restart Studio and try again.",true);
   row(["Try again",()=>openPanel("agents")]);
 }
}
