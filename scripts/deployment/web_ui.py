"""Plate Study dashboard template. Running this module prints the served HTML."""

PAGE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Plate Study · Protein estimation</title>
  <style>
    :root { --ink:#22362c; --muted:#6c776e; --green:#37654c; --light:#e9f0e7; --line:#dfe4da; --paper:#f6f5ef; --white:#fffefa; --orange:#a65c32; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--paper); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.5; }
    button,input { font:inherit; } button { cursor:pointer; } button:disabled { cursor:wait; opacity:.58; }
    .wrap { max-width:1210px; margin:auto; padding:28px 36px 44px; }
    header { display:flex; align-items:center; justify-content:space-between; padding-bottom:24px; border-bottom:1px solid var(--line); }
    .brand { display:flex; align-items:center; gap:11px; font-size:19px; letter-spacing:-.5px; font-weight:700; }
    .mark { width:32px; height:32px; border:2px solid var(--green); border-radius:50%; position:relative; }
    .mark:after { content:""; position:absolute; inset:6px; border:1px solid var(--green); border-radius:50%; }
    .pill { color:var(--green); background:var(--light); font-size:11px; font-weight:700; padding:7px 12px; border-radius:30px; letter-spacing:1px; }
    .intro { padding:34px 0 28px; }
    .eyebrow { font-size:11px; text-transform:uppercase; letter-spacing:1.7px; color:var(--green); font-weight:700; margin:0 0 10px; }
    h1 { font:500 clamp(30px,4vw,44px)/1.15 Georgia,"Times New Roman",serif; letter-spacing:-1.4px; margin:0 0 12px; }
    .subtitle { color:var(--muted); font-size:14px; margin:0; max-width:720px; }
    main { display:grid; grid-template-columns:1fr 1.08fr; gap:26px; align-items:start; }
    .panel { border:1px solid var(--line); background:var(--white); border-radius:18px; overflow:hidden; }
    .panel-head { display:flex; align-items:center; justify-content:space-between; padding:20px 22px 15px; }
    h2 { font-size:15px; letter-spacing:-.2px; margin:0; font-weight:650; }
    .step { color:var(--muted); font-size:10px; letter-spacing:1.2px; }
    .upload-pad { margin:0 20px; border-radius:12px; border:1px dashed #b8c5b8; min-height:270px; background:#f1f3ed; display:flex; align-items:center; justify-content:center; position:relative; overflow:hidden; transition:border-color .2s, background .2s; }
    .upload-pad.drag { background:#dce9dc; border-color:var(--green); }
    .upload-pad img { display:block; width:100%; max-height:330px; object-fit:contain; }
    .upload-copy { text-align:center; padding:38px 20px; }
    .photo-icon { font-size:27px; line-height:1; display:block; color:var(--green); margin-bottom:14px; }
    .upload-copy strong { display:block; font-size:15px; margin-bottom:5px; }
    .small { font-size:12px; color:var(--muted); }
    .choose { display:inline-block; border:1px solid #c4d0c4; background:var(--white); color:var(--green); padding:8px 17px; border-radius:7px; margin:15px 0 0; font-size:12px; font-weight:650; cursor:pointer; }
    .file-row { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:10px 22px 0; min-height:32px; }
    .filename { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:11px; color:var(--muted); }
    .text-button { border:0; background:transparent; color:var(--green); padding:0; font-size:12px; text-decoration:underline; }
    .primary { background:var(--green); border:0; border-radius:9px; color:white; font-size:13px; font-weight:650; padding:13px 16px; width:calc(100% - 40px); margin:12px 20px 18px; display:flex; justify-content:space-between; align-items:center; }
    .examples { padding:16px 20px 20px; border-top:1px solid var(--line); }
    .examples-label { font-size:11px; color:var(--muted); margin-bottom:10px; }
    .sample-row { display:grid; grid-template-columns:repeat(4,1fr); gap:9px; }
    .sample { padding:0; border:2px solid transparent; border-radius:8px; background:var(--paper); overflow:hidden; }
    .sample.selected { border-color:var(--green); }
    .sample img { width:100%; aspect-ratio:1.28; object-fit:cover; display:block; }
    .sample span { display:block; font-size:10px; color:var(--muted); padding:4px 0; }
    .result { padding:22px; }
    .result-label { font-size:11px; color:var(--muted); display:flex; align-items:center; gap:7px; }
    .dot { width:6px; height:6px; background:#b5bdb1; border-radius:100%; display:inline-block; }
    .dot.ready { background:var(--green); }
    .hero { background:var(--light); border-radius:12px; padding:22px; margin:15px 0 13px; min-height:154px; position:relative; }
    .hero-title { text-transform:uppercase; letter-spacing:1.3px; font-size:10px; color:var(--green); font-weight:700; }
    .number { font-size:58px; line-height:1.12; letter-spacing:-2.5px; margin:8px 0 2px; font-weight:500; }
    .number .unit { font-size:23px; letter-spacing:-.5px; margin-left:6px; color:#6a806c; }
    .interval { font-size:11px; color:#6a806c; }
    .nutrients { display:grid; grid-template-columns:repeat(4,1fr); gap:9px; }
    .nutrient { background:#f5f5ef; border-radius:8px; padding:11px 10px; }
    .nutrient .label { color:var(--muted); font-size:10px; margin-bottom:5px; }
    .nutrient .value { font-size:20px; font-weight:550; letter-spacing:-.6px; }
    .nutrient .unit { color:var(--muted); font-size:10px; font-weight:400; letter-spacing:0; }
    .ingredients { margin-top:23px; }
    .section-title { display:flex; align-items:center; justify-content:space-between; margin-bottom:13px; }
    .section-title .small { font-size:10px; }
    .ingr-row { display:grid; grid-template-columns:130px 1fr 35px; gap:10px; align-items:center; margin:11px 0; font-size:12px; }
    .ingr-name { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; text-transform:capitalize; }
    .bar-track { height:5px; border-radius:20px; background:#edf0e7; overflow:hidden; }
    .bar { height:100%; border-radius:20px; background:#8b9e8b; }
    .bar.present { background:var(--green); }
    .pct { text-align:right; font-size:10px; color:var(--muted); }
    .empty { color:var(--muted); font-size:12px; padding:13px 0 8px; line-height:1.7; }
    .empty-lines { height:5px; width:75%; background:#eff0e9; border-radius:6px; margin:16px 0; }
    .caption { font-size:10px; color:var(--muted); line-height:1.65; margin:15px 0 0; }
    .error { background:#f9ece3; color:#8e4826; padding:11px 13px; border-radius:8px; margin:0 20px 16px; font-size:12px; }
    .hidden { display:none!important; }
    .foot { margin-top:27px; display:grid; grid-template-columns:1fr 1fr; gap:26px; border-top:1px solid var(--line); padding-top:18px; }
    .foot strong { color:#55685a; font-size:11px; font-weight:650; }
    .foot p { margin:5px 0 0; font-size:11px; color:var(--muted); line-height:1.7; }
    .mode-note { margin:0 20px 14px; padding:10px 12px; background:var(--light); color:var(--green); border-radius:8px; font-size:12px; }
    .interval-note { margin-top:6px; font-size:10px; color:var(--muted); max-width:340px; }
    .model-label { padding:13px 22px; background:#f5f5ef; border-top:1px solid var(--line); font-size:10px; color:var(--muted); }
    .sr-only { position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip:rect(0,0,0,0); white-space:nowrap; border:0; }
    button:focus-visible,label:focus-visible { outline:3px solid #98b99b; outline-offset:3px; }
    @media(max-width:780px) { .wrap{padding:20px 18px 30px} main{grid-template-columns:1fr;gap:18px}.intro{padding:26px 0 22px}.foot{grid-template-columns:1fr;gap:15px} .upload-pad{min-height:230px}.result{padding:20px} }
    @media(max-width:420px) { .nutrients{grid-template-columns:repeat(2,1fr)}.ingr-row{grid-template-columns:115px 1fr 32px}.pill{font-size:9px;padding:6px 9px} }
  </style>
</head>
<body>
<div class="wrap">
  <header><div class="brand"><span class="mark" aria-hidden="true"></span>Plate Study</div><span class="pill">RESEARCH PROTOTYPE</span></header>
  <div class="intro"><p class="eyebrow">From image to estimate</p><h1>A closer look at your plate.</h1><p class="subtitle">Try the final RGB-D model on paired examples, or upload a photo for an RGB-only estimate.</p></div>
  <main>
    <section class="panel" aria-labelledby="photo-title">
      <div class="panel-head"><h2 id="photo-title">Your photograph</h2><span class="step">01 / INPUT</span></div>
      <div class="mode-note" id="mode-note">Choose an RGB-D example below for the final M3 model and its protein interval.</div>
      <div class="upload-pad" id="dropzone">
        <div class="upload-copy" id="upload-copy"><span class="photo-icon" aria-hidden="true">⊕</span><strong>Drop a food photograph here</strong><span class="small">PNG, JPEG, WebP, AVIF or HEIC/HEIF · up to 10 MB</span><br><button class="choose" id="choose">Choose a photo</button></div>
        <img id="preview" class="hidden" alt="Selected food photograph">
      </div>
      <input type="file" id="file" class="sr-only" accept=".jpg,.jpeg,.jpe,.mpo,.png,.webp,.avif,.heic,.heif,image/png,image/jpeg,image/webp,image/avif,image/heic,image/heif" aria-label="Choose food photograph">
      <div class="file-row"><span class="filename" id="filename">For best results, photograph the whole plate from above.</span><button class="text-button hidden" id="change">Change</button></div>
      <button class="primary" id="estimate" disabled><span id="button-label">Estimate nutrition</span><span aria-hidden="true">↗</span></button>
      <div class="error hidden" id="error" role="alert"></div>
      <div class="examples"><div class="examples-label">Final M3 model · held-out photos with paired sensor depth</div><div class="sample-row" id="samples"></div></div>
    </section>
    <section class="panel" aria-labelledby="result-title">
      <div class="panel-head"><h2 id="result-title">Estimated nutrition</h2><span class="step">02 / RESULTS</span></div>
      <div class="result" aria-live="polite" aria-atomic="false">
        <div class="result-label"><span class="dot" id="status-dot"></span><span id="status">Select a photograph to begin</span></div>
        <div class="hero"><div class="hero-title">Protein · whole plate</div><div class="number"><span id="protein">—</span><span class="unit">g</span></div><div class="interval" id="interval">Choose a paired example for a protein interval</div><div class="interval-note" id="interval-note"></div></div>
        <div class="nutrients">
          <div class="nutrient"><div class="label">Energy</div><div class="value"><span id="calories">—</span> <span class="unit">kcal</span></div></div>
          <div class="nutrient"><div class="label">Food mass</div><div class="value"><span id="mass">—</span> <span class="unit">g</span></div></div>
          <div class="nutrient"><div class="label">Fat</div><div class="value"><span id="fat">—</span> <span class="unit">g</span></div></div>
          <div class="nutrient"><div class="label">Carbohydrate</div><div class="value"><span id="carb">—</span> <span class="unit">g</span></div></div>
        </div>
        <div class="ingredients"><div class="section-title"><h2>Ingredient scores</h2><span class="small" id="ingredient-count">30-label vocabulary</span></div><div id="ingredient-list"><div class="empty">Ingredient scores will appear with your estimate.<div class="empty-lines"></div><div class="empty-lines" style="width:58%"></div><div class="empty-lines" style="width:68%"></div></div></div><button class="text-button hidden" id="toggle">Show all 30 labels</button><p class="caption">Darker bars pass each ingredient's validation-set threshold. Scores are separate recognition outputs and do not change this nutrition estimate.</p></div>
      </div>
      <div class="model-label" id="model-label">P4-selected champion: M3 RGB + sensor depth, seed 0<br>Photo uploads: M1 RGB fallback · A1 ingredient recognition in both modes</div>
    </section>
  </main>
  <footer class="foot"><div><strong>Interpret as a research estimate</strong><p>Trained on overhead cafeteria images. Results on new cuisines, mixed dishes or casual phone photographs have not been validated. These values are estimates, not measured nutrition.</p></div><div><strong>Runs on this computer</strong><p>Photographs are processed locally without being saved by this demo. Example images come from the held-out test set. No training or feedback collection occurs during a prediction.</p></div></footer>
</div>
<script>
  const $ = id => document.getElementById(id);
  let encodedImage = null, selectedExample = null, ingredients = [], expanded = false, busy = false, loadingPhoto = false, selectionVersion = 0, activeRequest = null;
  const localServer = location.protocol === 'http:' || location.protocol === 'https:';
  const clearError = () => { $('error').classList.add('hidden'); $('error').textContent = ''; };
  const showError = message => { $('error').textContent = message; $('error').classList.remove('hidden'); };
  const toDataURL = blob => new Promise((resolve,reject) => { const reader=new FileReader(); reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(blob); });
  const MAX_PHOTO_BYTES=10*1024*1024, HEIF_HELP='This browser could not prepare this HEIC/HEIF photo. In Preview, choose File > Export > JPEG, then upload the exported file.';
  function photoTypeAllowed(blob,name) {
    const type=(blob.type||'').split(';')[0].trim().toLowerCase();
    const known=['image/png','image/x-png','image/jpeg','image/jpg','image/jpe','image/pjpeg','image/x-jpeg','image/mpo','image/x-mpo','image/webp','image/avif','image/heic','image/heif'];
    const generic=['','application/octet-stream','binary/octet-stream','application/binary','application/x-binary'];
    return known.includes(type)||(generic.includes(type)&&/\.(jpe?g|jpe|mpo|png|webp|avif|heic|heif)$/i.test(name));
  }
  function photoBase64(data) {
    const comma=typeof data==='string'?data.indexOf(','):-1;
    if(comma<0||!/^data:[^,]*;base64$/i.test(data.slice(0,comma))||!data.slice(comma+1))throw new Error('The photo could not be loaded. Try another file.');
    return data.slice(comma+1);
  }
  function heifKind(encoded) {
    // Only inspect a bounded ISO-BMFF ftyp box. JPEG/MPO/PNG/WebP/AVIF
    // bytes are never re-encoded; their real format is checked by the server.
    const head=atob(encoded.slice(0,Math.ceil(4096/3)*4));
    if(head.length<16||head.slice(4,8)!=='ftyp')return null;
    const size=((head.charCodeAt(0)*256+head.charCodeAt(1))*256+head.charCodeAt(2))*256+head.charCodeAt(3);
    if(size<16||size>4096||size>head.length||size%4)return 'unsupported';
    const brands=[head.slice(8,12)];
    for(let i=16;i<size;i+=4)brands.push(head.slice(i,i+4));
    if(brands.some(x=>['msf1','hevc','hevx','hevm','hevs','avis'].includes(x)))return 'sequence';
    return brands.some(x=>['heic','heix'].includes(x))?'still':null;
  }
  function heifToJpeg(data) {
    return new Promise((resolve,reject)=>{
      const photo=new Image();
      photo.onerror=()=>reject(new Error(HEIF_HELP));
      photo.onload=()=>{
        let canvas;
        try {
          const width=photo.naturalWidth,height=photo.naturalHeight;
          if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||width>8192||height>8192||width*height>25000000)throw new Error('Use a photo with at most 25 million pixels and 8192 pixels per side. Export a smaller JPEG in Preview.');
          canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
          const context=canvas.getContext('2d');if(!context)throw new Error(HEIF_HELP);
          context.drawImage(photo,0,0);
          const jpeg=canvas.toDataURL('image/jpeg',.92);
          if(!jpeg.startsWith('data:image/jpeg;base64,'))throw new Error(HEIF_HELP);
          const encoded=photoBase64(jpeg),padding=encoded.endsWith('==')?2:encoded.endsWith('=')?1:0;
          if(encoded.length/4*3-padding>MAX_PHOTO_BYTES)throw new Error('The converted photo exceeds 10 MB. Export a smaller JPEG in Preview.');
          resolve(encoded);
        } catch(error) { reject(error instanceof Error?error:new Error(HEIF_HELP)); }
        finally { if(canvas){canvas.width=0;canvas.height=0;}photo.onload=null;photo.onerror=null; }
      };
      photo.src=data;
    });
  }
  function resetResults() {
    ['protein','calories','mass','fat','carb'].forEach(x => $(x).textContent='—');
    $('status').textContent='Ready to estimate';$('status-dot').classList.remove('ready');
    $('interval').textContent=selectedExample?'Nominal 90% relative interval appears after inference':'No calibrated interval for RGB-only uploads';
    $('interval-note').textContent='';
    $('model-label').textContent=selectedExample?'Final champion · B_M3_rgbd-late_s0 + A_A1_resnet50_s0':'RGB fallback · B_M1_rgb_s0 + A_A1_resnet50_s0';
    $('ingredient-list').replaceChildren();const p=document.createElement('p');p.className='empty';p.textContent='Run the estimate to see ingredient scores.';$('ingredient-list').appendChild(p);
    $('toggle').classList.add('hidden');$('ingredient-count').textContent='30-label vocabulary'; ingredients=[];
  }
  function syncControls() {
    $('estimate').disabled=busy||loadingPhoto||(!encodedImage&&!selectedExample);
    $('choose').disabled=busy;$('change').disabled=busy;$('file').disabled=busy;
    document.querySelectorAll('.sample').forEach(x=>x.disabled=busy);
  }
  function showSelection(preview,name) {
    $('preview').src=preview;$('preview').classList.remove('hidden');$('upload-copy').classList.add('hidden');$('change').classList.remove('hidden');$('filename').textContent=name;
    document.querySelectorAll('.sample').forEach(x=>x.classList.toggle('selected',x.dataset.id===selectedExample));
    $('mode-note').textContent=selectedExample?'Final M3 · this example includes its matching sensor depth.':'M1 RGB fallback · your upload has no sensor depth. No calibrated interval is available.';
    resetResults();syncControls();
  }
  async function selectPhoto(blob,name) {
    if(busy)return;clearError();
    const version=++selectionVersion;
    // Retire the previous input before validation, including rejected files.
    // A rejected selection must also invalidate any older pending read.
    loadingPhoto=false;selectedExample=null;encodedImage=null;
    $('preview').removeAttribute('src');$('preview').classList.add('hidden');
    $('upload-copy').classList.remove('hidden');$('change').classList.add('hidden');$('file').value='';$('filename').textContent='Choose another photograph';
    document.querySelectorAll('.sample').forEach(x=>x.classList.remove('selected'));
    resetResults();$('status').textContent='Choose a photograph';
    $('mode-note').textContent='Choose a paired example or upload a still photograph.';syncControls();
    if(!localServer){showError('Start the local demo, then open http://127.0.0.1:7860.');return;}
    if(blob.size>MAX_PHOTO_BYTES){showError('Choose an image no larger than 10 MB.');return;}
    if(!photoTypeAllowed(blob,name)){showError('Choose a still PNG, JPEG, WebP, AVIF or HEIC/HEIF photograph.');return;}
    loadingPhoto=true;$('filename').textContent='Loading '+name+'…';$('status').textContent='Loading photograph…';
    $('mode-note').textContent='Loading an RGB upload. Estimation starts after the photo is ready.';
    syncControls();
    try {
      const data=await toDataURL(blob);
      if(version!==selectionVersion||busy)return;
      const raw=photoBase64(data),kind=heifKind(raw);
      if(kind==='sequence')throw new Error('Choose a still photograph instead of an animation or image sequence.');
      const heifHint=/\.(heic|heif)$/i.test(name)||/^image\/hei[cf](?:;|$)/i.test(blob.type||'');
      if(heifHint&&kind!=='still')throw new Error(HEIF_HELP);
      const prepared=kind==='still'?await heifToJpeg(data):raw;
      if(version!==selectionVersion||busy)return;
      encodedImage=prepared;loadingPhoto=false;showSelection(data,name+(kind==='still'?' · converted to JPEG locally':''));
    }
    catch(error) {
      if(version!==selectionVersion||busy)return;
      $('status').textContent='Choose another photograph';$('filename').textContent='Photo could not be loaded';
      showError(error.message||'The photo could not be loaded. Try another file.');
    }
    finally {
      if(version===selectionVersion){loadingPhoto=false;syncControls();}
    }
  }
  function selectExample(sample) {
    if(busy)return;clearError();++selectionVersion;loadingPhoto=false;selectedExample=sample.id;encodedImage=null;
    showSelection(sample.image_url,'Nutrition5k · '+sample.id+' · paired RGB-D');
  }
  $('choose').onclick=()=>$('file').click();$('change').onclick=()=>$('file').click();
  $('file').onchange=()=>{if($('file').files[0])selectPhoto($('file').files[0],$('file').files[0].name);};
  ['dragenter','dragover'].forEach(event=>$('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.add('drag');}));
  ['dragleave','drop'].forEach(event=>$('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.remove('drag');}));
  $('dropzone').addEventListener('drop',e=>{if(e.dataTransfer.files[0])selectPhoto(e.dataTransfer.files[0],e.dataTransfer.files[0].name);});
  function renderIngredients() {
    $('ingredient-list').replaceChildren();
    ingredients.slice(0,expanded?30:8).forEach(item=>{const row=document.createElement('div');row.className='ingr-row';const name=document.createElement('span');name.className='ingr-name';name.textContent=item.name;name.title=item.name;const track=document.createElement('div');track.className='bar-track';const bar=document.createElement('div');bar.className='bar'+(item.present?' present':'');bar.style.width=(100*item.probability)+'%';track.appendChild(bar);const pct=document.createElement('span');pct.className='pct';pct.textContent=Math.round(100*item.probability)+'%';row.append(name,track,pct);$('ingredient-list').appendChild(row);});
    $('toggle').textContent=expanded?'Show top 8 labels':'Show all 30 labels';
  }
  $('toggle').onclick=()=>{expanded=!expanded;renderIngredients();};
  $('estimate').onclick=async()=>{
    if((!encodedImage&&!selectedExample)||busy||loadingPhoto)return;
    // Freeze this exact input version for the entire request, including JSON
    // decoding. Any invalidated response must not render beside a newer photo.
    const requestVersion=++selectionVersion;
    activeRequest=requestVersion;
    const payload=selectedExample?{example_id:selectedExample}:{image_base64:encodedImage};
    clearError();busy=true;syncControls();$('button-label').textContent='Estimating…';$('status').textContent='Processing your photograph…';
    try{
      const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      const result=await response.json();
      if(requestVersion!==selectionVersion||activeRequest!==requestVersion)return;
      if(!response.ok)throw new Error(result.error||'The estimate could not be completed.');
      Object.entries(result.nutrition).forEach(([key,value])=>{if($(key))$(key).textContent=value.toFixed(key==='calories'||key==='mass'?0:1);});
      ingredients=[...result.ingredients].sort((a,b)=>b.probability-a.probability);expanded=false;renderIngredients();$('toggle').classList.remove('hidden');$('ingredient-count').textContent=ingredients.filter(x=>x.present).length+' above threshold';
      $('status').textContent=result.mode==='champion_rgbd'?'Final M3 estimate · RGB + paired depth':'M1 fallback estimate · RGB only';$('status-dot').classList.add('ready');
      $('model-label').textContent='Nutrition: '+result.models.nutrition+' · Ingredients: '+result.models.ingredients;
      $('interval').textContent=result.protein_interval_g?'Nominal 90% protein interval: '+result.protein_interval_g.map(x=>x.toFixed(1)).join('–')+' g':'No calibrated interval for RGB-only uploads';
      $('interval-note').textContent=result.interval_note||'';
    }
    catch(error){
      if(requestVersion===selectionVersion&&activeRequest===requestVersion){showError(error.message||'Connection failed. Check that the local demo is running.');$('status').textContent='Estimate unavailable';}
    }
    finally{
      if(activeRequest===requestVersion){activeRequest=null;busy=false;$('button-label').textContent='Estimate nutrition';syncControls();}
    }
  };
  (async()=>{
    if(!localServer){showError('Start the local demo, then open http://127.0.0.1:7860. This HTML preview cannot run the models.');$('samples').textContent='Examples appear when the local server is running.';return;}
    try{
      const response=await fetch('/api/examples');if(!response.ok)throw new Error();const data=await response.json();
      data.examples.forEach((sample,index)=>{const button=document.createElement('button');button.className='sample';button.dataset.id=sample.id;button.setAttribute('aria-label','Use RGB-D example '+(index+1));const image=document.createElement('img');image.src=sample.image_url;image.alt='Food plate example '+(index+1);const label=document.createElement('span');label.textContent='RGB-D '+(index+1);button.append(image,label);button.onclick=()=>selectExample(sample);$('samples').appendChild(button);});
    }catch{$('samples').textContent='Examples are unavailable. You can still upload a photograph for the RGB fallback.';}
  })();
</script>
</body>
</html>
'''

if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(PAGE.encode("utf-8"))
