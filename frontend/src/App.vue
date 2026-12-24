<script setup>
import {ref,computed,onBeforeUnmount} from 'vue'
import './lab.css'

const engines = [{id:'cpp',name:'ONNX Runtime',lang:'C++'}, {id:'python',name:'PyTorch',lang:'Python'}]
const source=ref(null), image=ref(''), labels=ref([]), input=ref(null)
const active=ref(false), dragging=ref(false), warning=ref(''), rows=ref({}), metric=ref('model')
const stages=[
  {key:'decode',label:'解码'}, {key:'preprocess',label:'预处理'},
  {key:'model',label:'模型计算'}, {key:'postprocess',label:'后处理'},
  {key:'other',label:'其他耗时'}
]
const retried=ref(false)
const hasProfile=computed(()=>engines.every(e=>rows.value[e.id]?.phases))
function share(id,key){
  const max=Math.max(...engines.map(e=>rows.value[e.id].phases[key]))
  return max ? rows.value[id].phases[key]/max*100 : 0
}
function profile(timings,us,total){
  if(timings===undefined)return null
  const parts={}
  let sum=0
  for(const {key} of stages.slice(0,4)){
    const value=timings?.[key]
    if(!Number.isSafeInteger(value)||value<0)throw Error('推理阶段计时异常')
    parts[key]=value/1000
    sum+=parts[key]
  }
  if(timings.model!==us || sum>total+1)throw Error('计时区间不一致')
  parts.other=Math.max(0,total-sum)
  return parts
}
const base = new URL('./',location.href)
fetch(new URL('imagenet_classes.json', base)).then(r=>r.json()).then(v=>{if(Array.isArray(v)) labels.value=v}).catch(()=>{})
const longest=computed(()=>Math.max(0.001,...Object.values(rows.value).map(v=>v[metric.value]||0)))
const ready=computed(()=>engines.every(e=>rows.value[e.id]?.indices))
const match=computed(()=>ready.value && rows.value.cpp.indices.every((v,i)=>v===rows.value.python.indices[i]))
const gap=computed(()=>match.value ? Math.max(...rows.value.cpp.prob.map((v,i)=>Math.abs(v-rows.value.python.prob[i]))) : null)
const title=computed(()=>{
  if (!ready.value) return active.value?'正在对比':'等待两端结果'
  if (retried.value) return '含单侧重试，两端采样时间不同'
  if (!match.value) return '两端分类顺序有差异'
  const diff=rows.value.python[metric.value]-rows.value.cpp[metric.value]
  return Math.abs(diff)<.01?'两端耗时接近':(diff>0?'ONNX Runtime':'PyTorch')+' 本次少用 '+Math.abs(diff).toFixed(2)+' ms'
})
let current,selection=0
function release(){ if(image.value) URL.revokeObjectURL(image.value); image.value='' }
function clear(){
  selection++;cancel();release()
  source.value=null;rows.value={};warning.value='';input.value.value=''
}
async function choose(file,example=false){
  dragging.value=false
  if(!file)return
  clear()
  if(!['image/jpeg','image/png'].includes(file.type)||!file.size||file.size>10485760){
    warning.value='请选择 10 MiB 以内的 JPG 或 PNG 图片。';return
  }
  const id=selection, url=URL.createObjectURL(file)
  const preview=new Image()
  preview.src=url
  try{
    await preview.decode()
    if(id!==selection){URL.revokeObjectURL(url);return}
    if(preview.naturalWidth*preview.naturalHeight>8000000){
      URL.revokeObjectURL(url)
      warning.value='图片超过 800 万像素，请缩小后重试。'
      return
    }
    image.value=url;source.value={file,example,width:preview.naturalWidth,height:preview.naturalHeight}
  }catch{
    URL.revokeObjectURL(url)
    if(id===selection)warning.value='无法解码图片，请检查文件。'
  }
}
const loadingExample=ref(false)
const exampleURL=new URL('sample.jpg',base)
async function demo(){
  if (loadingExample.value || active.value) return
  loadingExample.value=true
  const id=selection
  try{
    const response=await fetch(exampleURL,{signal:AbortSignal.timeout(12000)})
    if(!response.ok) throw Error()
    const bytes=await response.blob()
    if(id!==selection)return
    const file=new File([bytes],'sample.jpg',{type:'image/jpeg'})
    await choose(file,true)
    if(source.value?.file===file){loadingExample.value=false;await run()}
  }catch{
    if(id===selection)warning.value='示例暂时不可用，请选择本地图片。'
  }finally{loadingExample.value=false}
}
async function run(only=null){
  if(active.value || !source.value)return
  const req=new AbortController();current=req;active.value=true
  retried.value=!!only
  if(only)delete rows.value[only]
  else rows.value={}
  const {file,example}=source.value
  const timer=setTimeout(()=>req.abort(),30000)
  try{
    await Promise.all(engines.filter(e=>!only||e.id===only).map(async e=>{
      const start=performance.now()
      try{
        const endpoint=new URL('api/'+e.id+'/inference',base)
        const post=demo=>fetch(demo?endpoint.href+'?example=1':endpoint.href,{
          method:'POST',headers:{'Content-Type':'application/octet-stream'},body:demo?null:file,signal:req.signal})
        let direct=example
        let r=await post(direct)
        if(direct&&r.status===400){
          direct=false
          r=await post(false)
        }
        if(!r.ok)throw Error(r.status===429?'请求较多，请稍后重试':r.status===413?'图片过大':r.status===400?'无法识别图片':'服务错误 '+r.status)
        const text=await r.text(),total=performance.now()-start
        const {top5_indices:indices,top5_probabilities:prob,inference_time_us:us,timings_us}=JSON.parse(text)
        if(!Number.isFinite(us)||us<0||!Array.isArray(indices)||indices.length!==5||
          new Set(indices).size!==5||indices.some(x=>!Number.isInteger(x)||x<0||x>999)||
          !Array.isArray(prob)||prob.length!==5||prob.some(x=>!Number.isFinite(x)||x<0||x>1)||
          prob.reduce((a,b)=>a+b,0)>1.00001)throw Error('响应格式不匹配，请检查后端版本')
        if(current===req)rows.value[e.id]={input:direct?'server-example':'upload',model:us/1000,total,indices,prob,phases:profile(timings_us,us,total)}
      }catch(err){
        if(current===req)rows.value[e.id]={error:req.signal.aborted?'请求超时，请重试':err instanceof TypeError?'网络连接失败':err instanceof SyntaxError?'服务未返回 JSON':err.message}
      }
    }))
  }finally{clearTimeout(timer);if(current===req)active.value=false}
}
function cancel(){current?.abort();current=null;active.value=false;rows.value={}}
function download(){
  const data={singleSideRetry:retried.value,image:source.value.file.name,units:'ms',model:'ResNet18',maxTop5ProbabilityDelta:gap.value,results:rows.value}
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))
  a.download='resnet18-results.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
onBeforeUnmount(()=>{selection++;cancel();release()})

const reportDialog=ref(null), report=ref(null), reportError=ref(false), scope=ref('inference')
const reportUrl=new URL('resnet18-100.json',base).href
const quantiles=[['p50_ms','P50'],['p95_ms','P95'],['p99_ms','P99'],['mean_ms','均值']]
const maxLatency=computed(()=>report.value ? Math.max(...engines.flatMap(e=>
  quantiles.map(([q])=>report.value.stats[e.id][scope.value][q]))) : 1)
async function showReport(){
  if(!reportDialog.value.open)reportDialog.value.showModal()
  if(report.value)return
  reportError.value=false
  try{
    const response=await fetch(reportUrl,{signal:AbortSignal.timeout(10000),cache:'no-cache'})
    if(!response.ok)throw Error()
    const data=await response.json()
    if(data.schema!==2||data.count!==100||data.samples?.length!==data.count||
      !Number.isFinite(data.max_probability_delta)||
      !engines.every(e=>['inference','http'].every(k=>quantiles.every(([q])=>{
        const n=data.stats?.[e.id]?.[k]?.[q]
        return Number.isFinite(n)&&n>0
      }))))throw Error()
    report.value=data
  }catch{reportError.value=true}
}
</script>

<template>
<header><nav>
  <strong><svg class="logo" width="34" height="34" viewBox="0 0 36 36" aria-hidden="true"><rect width="36" height="36" rx="11" fill="#3847f2"/><path d="M8 21V15m5 12V9m5 15V12m5 15V9m5 12V15" stroke="#fff" stroke-width="2.7" stroke-linecap="round"/></svg>Inference Lab</strong>
  <button id="reportButton" aria-haspopup="dialog" @click="showReport"><svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M3 3v14h14M7 13v-3m4 3V5m4 8V8"/></svg>基准报告</button>
  <a href="https://project.djz.asia/"><svg  width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z"/></svg> 项目导航</a>
</nav></header>
<main>
  <div class="headline">
    <div><div class="eyebrow">RESNET18 <span>/</span> IMAGENET 1K</div>
    <h1>图像推理对比</h1><p>同一张图，两套推理引擎。查看预测差异与响应耗时。</p></div>
    <svg class="wave" viewBox="0 0 540 148" aria-hidden="true">
      <defs><linearGradient id="thread"><stop stop-color="#4556ff" stop-opacity="0"/><stop offset=".25" stop-color="#4851f9"/><stop offset=".62" stop-color="#9565ff"/><stop offset="1" stop-color="#16bdcc"/></linearGradient></defs>
      <path v-for="i in 39" :key="i" :d="'M0 '+(65+i*1.3)+' C125 '+(158-i*3.9)+' 128 '+(-86+i*5.9)+' 260 73 S394 '+(148-i*5.5)+' 540 '+(45+i*1.6)" fill="none" stroke="url(#thread)" stroke-width="1.05" opacity=".51"/>
    </svg>
  </div>
  <div class="workspace">
    <section class="input">
      <h2><svg  width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2zM3 17l5-5 4 4 4-6 5 6M8 7a1 1 0 1 0 .1 0"/></svg>输入图像<button v-if="image" class="plain" @click="clear">移除</button></h2>
      <input type="file" ref="input" accept="image/png,image/jpeg" hidden @change="choose($event.target.files[0])">
      <button class="drop" aria-label="上传或更换图片" :class="{dragging,scan:active}" @click="input.click()" @dragover.prevent="dragging=true" @dragleave="dragging=false" @drop.prevent="choose($event.dataTransfer.files[0])">
        <img :src="image||exampleURL.href" :alt="source&&!source.example?'待分类图片':'萨摩耶犬示例图片'" :class="{example:!source||source.example}">
        <span v-if="!source||source.example" class="badge">示例图片</span>
        <span class="replace">{{dragging?'松开以选择图片':'更换图片'}}</span>
        <i v-if="active"></i>
      </button>
      <div class="file">
        <span v-if="source&&!source.example">{{source.file.name}}</span>
        <a v-else href="https://github.com/pytorch/hub/blob/master/images/dog.jpg" target="_blank" rel="noopener">PyTorch 示例 <svg  width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 17 17 7M7 7h10v10"/></svg></a>
        <code>{{source?source.width+' × '+source.height:'1546 × 1213'}}</code>
      </div>
      <button class="primary" :disabled="!source&&loadingExample" @click="active?cancel():source?run():demo()">
        <svg v-if="active" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 5h14v14H5z"/></svg><svg v-else width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 4v16l13-8z"/></svg>
        {{active?'停止对比':source?(Object.keys(rows).length?'重新对比':'开始对比'):loadingExample?'加载中…':'试用示例'}}
      </button>
      <button class="upload" @click="input.click()" @dragover.prevent @drop.prevent="choose($event.dataTransfer.files[0])"><svg  width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 16V3m-5 5 5-5 5 5M4 15v4q0 2 2 2h12q2 0 2-2v-4"/></svg>上传自己的图片</button>
      <p v-if="warning" class="error" role="alert">{{warning}}</p>
      <p v-else class="limit">支持拖入 JPG、PNG<br>最大 10 MiB，最多 800 万像素</p>
    </section>
    <section class="timing"><h2><svg  width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 7v5l3 2M12 3a9 9 0 1 0 .01 0Z"/></svg>耗时对比
      <span class="switch"><button v-for="(name,key) in {model:'模型推理',total:'端到端'}" :key="key" :aria-pressed="metric===key" @click="metric=key">{{name}}</button></span></h2>
      <div class="engine" v-for="e in engines" :key="e.id" :class="e.id">
        <div class="line"><i></i><b>{{e.name}}</b><code>{{e.lang}}</code><strong>{{rows[e.id]?.[metric]?.toFixed(2)??'—'}} <small>ms</small></strong></div>
        <div class="track" :class="{busy:active&&!rows[e.id]}"><div :style="{width:((rows[e.id]?.[metric]||0)/longest*100)+'%'}"></div></div>
        <div v-if="rows[e.id]?.error" class="error" role="alert"><span>{{rows[e.id].error}}</span>
          <button v-if="!active" class="retry" @click="run(e.id)">重试 {{e.name}}</button>
        </div>
      </div>
      <div class="summary" aria-live="polite"><b v-if="ready||active">{{title}}</b>{{metric==='model'?'仅统计模型前向计算，不含预处理。':ready&&engines.every(e=>rows[e.id].input==='server-example')?'示例由服务端读取，计时不含下载预览图。':'包含图片传输、服务排队与推理时间。'}}</div>
      <details v-if="hasProfile" class="profile">
        <summary>处理耗时明细 <small>毫秒 · ms</small></summary>
        <div class="phaseHead"><span>处理阶段</span><b>ONNX Runtime</b><b>PyTorch</b></div>
        <div v-for="stage in stages" :key="stage.key" class="phaseRow">
          <span>{{stage.label}}</span>
          <div v-for="e in engines" :key="e.id" :class="e.id">
            <i aria-hidden="true" :style="{width:share(e.id,stage.key)+'%'}"></i>
            <code>{{rows[e.id].phases[stage.key].toFixed(3)}}</code>
          </div>
        </div>
        <p>每行按该阶段较慢的一端对齐。其他耗时为端到端减去四个服务端阶段，包含传输、排队和序列化。</p>
      </details>
    </section>
    <section class="results"><h2><svg  width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 4v16h17M9 15v-4m5 4V5m5 10V8"/></svg>分类结果 <small>Top 5</small>
      <button class="export" :disabled="!ready" @click="download"><svg  width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v13m-5-5 5 5 5-5M4 15v4q0 2 2 2h12q2 0 2-2v-4"/></svg>导出 JSON</button></h2>
      <template v-if="Object.values(rows).some(v=>v.indices)">
        <table><thead><tr><th>排名</th><th class="cpp"><i></i>ONNX Runtime</th><th class="python"><i></i>PyTorch</th></tr></thead>
        <tbody><tr v-for="(_,idx) in 5" :key="idx" :class="{diff:ready&&rows.cpp.indices[idx]!==rows.python.indices[idx]}">
          <td>{{idx+1}}</td><td v-for="e in engines" :key="e.id" :class="e.id"><div class="pair" v-if="rows[e.id]?.indices" :style="{'--share':rows[e.id].prob[idx]*100+'%'}">
          {{labels[rows[e.id].indices[idx]]??('#'+rows[e.id].indices[idx])}}<code>{{(rows[e.id].prob[idx]*100).toFixed(2)}}%</code></div><span v-else>—</span></td>
        </tr></tbody></table>
        <p class="foot" v-if="ready"><b>{{match?'两端类别与排序一致':'两端排序有差异'}}</b><span v-if="gap!==null">最大概率绝对差 {{gap.toExponential(2)}}</span></p>
      </template>
      <div v-else class="empty" role="status">
        <svg viewBox="0 0 134 80" width="128" fill="none" aria-hidden="true">
          <g transform="rotate(-11 52 38)"><rect x="22" y="9" width="78" height="57" rx="9" fill="#e1e6ff" stroke="#cbd4ff"/></g>
          <rect x="33" y="13" width="78" height="57" rx="9" fill="#fff" stroke="#acb9f8"/>
          <path d="M46 27h49M46 41h33M46 55h19" stroke="#8e9cff" stroke-width="6" stroke-linecap="round"/>
          <circle cx="99" cy="54" r="14" fill="#e4ecff" stroke="#5666ff" stroke-width="3"/><path d="m109 64 10 10" stroke="#5666ff" stroke-width="5" stroke-linecap="round"/>
        </svg>
        <b>{{active?'正在对比两套引擎':Object.keys(rows).length?'这次未获得结果':'等待分类结果'}}</b>
        <p>{{active?'结果会在这里逐项显示':Object.keys(rows).length?'请检查上方提示后重试':source?'点击「开始对比」查看预测类别和概率':'试用示例或上传图片，查看前五项预测'}}</p>
      </div>
    </section>
  </div>
</main>
<dialog id="bench" ref="reportDialog" aria-labelledby="benchTitle">
  <div class="benchHead">
    <div><div class="eyebrow">RESNET18　/　CPU</div><h2 id="benchTitle">100 轮推理基准报告</h2></div>
    <button id="dismiss" aria-label="关闭报告" @click="reportDialog.close()">×</button>
  </div>
  <div v-if="reportError" role="alert">报告暂时无法加载。<button @click="showReport">重新加载</button></div>
  <div v-else-if="!report" role="status">正在读取样本…</div>
  <template v-else>
    <p class="benchSub">{{report.started_utc.slice(0,10)}} · 固定示例图片 · 服务器本机采样</p>
    <div class="benchTools">
      <div class="keys"><span v-for="e in engines" :key="e.id" :class="e.id">{{e.name}}</span></div>
      <div class="switch"><button v-for="(label,key) in {inference:'模型耗时',http:'本机 HTTP'}" :key="key" :aria-pressed="scope===key" @click="scope=key">{{label}}</button></div>
    </div>
    <div class="benchGraph">
      <div class="benchRow" v-for="[key,label] in quantiles" :key="key">
        <b>{{label}}</b>
        <div><div v-for="e in engines" :key="e.id" class="barRow" :class="e.id">
          <i aria-hidden="true"><i :style="{width:100*report.stats[e.id][scope][key]/maxLatency+'%'}"></i></i>
          <code :aria-label="e.name+' '+report.stats[e.id][scope][key].toFixed(2)+' 毫秒'">{{report.stats[e.id][scope][key].toFixed(2)}} ms</code>
        </div></div>
      </div>
    </div>
    <p class="benchSub">{{scope==='inference'?'模型耗时只计前向计算。':'本机 HTTP 包括请求传输、预处理、推理与响应读取。'}}P95 表示 100 次测量中至少 95 次耗时不超过该值。数值越低越快。</p>
    <div class="accuracy"><b>100 / 100 轮 Top‑5 排序一致</b><span>最大概率绝对差 {{report.max_probability_delta.toExponential(2)}}</span></div>
    <p class="benchSub">各预热 {{report.warmup}} 次，再交替先后顺序串行测量，每轮间隔 {{report.interval_s}} 秒。两端 CPU 配额均为 0.8 核。ONNX 使用双线程，关闭空转等待。结果仅代表这张图和本次部署，不能推算公网吞吐量。</p>
    <div class="benchBottom"><span>ONNX Runtime 1.15.1 · PyTorch 2.4.1 CPU</span><a :href="reportUrl" download="resnet18-100.json">下载原始样本 ↓</a></div>
  </template>
</dialog>
</template>
