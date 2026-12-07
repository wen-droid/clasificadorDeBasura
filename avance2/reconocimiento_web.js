let mode = 'primero', cameraRequest = 0, requesting = false, timer = null, frozen = false, centerCrop = false;
let pending = null, displayed = null;
const CENTER_RATIO = 0.6;
const video = $('video');
const frame = document.createElement('canvas');
const view = frame.getContext('2d', {willReadFrequently:true});
const workerSource = $('cnn-engine').textContent + $('cluster-engine').textContent + `
let scene, initial, cluster;
onmessage = ({data}) => {
  try {
    if (data.type === 'init') {
      const decode = weights => Object.fromEntries(Object.entries(weights).map(([k,v]) => [k,decodeWeights(v)]));
      scene = decode(data.scene);
      initial = decode(data.initial);
      cluster = data.cluster;
      postMessage({type:'ready'});
      return;
    }
    const started = performance.now();
    const {rgba,width,height,mode,version,origin} = data;
    const x = preprocessRGBA(rgba,width,height);
    const scores = predictCNN(x,scene);
    const details = mode === 'segundo' ? {
      initial: predictCNN(x,initial), group: compareModels(rgba,width,height,cluster)
    } : null;
    postMessage({type:'result',scores,details,version,origin,ms:performance.now()-started});
  } catch (error) {
    postMessage({type:'error',message:error.message,version:data.version});
  }
};`;
const payload = JSON.parse($('cluster-model').textContent);

function error(text = '') { $('error').textContent = text; }
function resetResult() {
  displayed = null;
  $('empty').hidden = false;
  $('result').hidden = true;
  $('resultStatus').textContent = 'Esperando una imagen';
  document.querySelectorAll('.material.predicted').forEach(card => card.classList.remove('predicted'));
}
function updateGuideBox() {
  const box = $('guideBox');
  const active = Boolean(stream) && mode === 'segundo' && centerCrop && video.videoWidth > 0 && video.videoHeight > 0;
  box.hidden = !active;
  if (!active) return;
  const side = Math.min(video.videoWidth, video.videoHeight) * CENTER_RATIO;
  box.style.width = (100 * side / video.videoWidth).toFixed(2) + '%';
  box.style.height = (100 * side / video.videoHeight).toFixed(2) + '%';
}
function cameraRect() {
  const w = video.videoWidth, h = video.videoHeight;
  if (mode === 'segundo' && centerCrop) {
    const side = Math.max(1, Math.round(Math.min(w, h) * CENTER_RATIO));
    return [Math.round((w - side) / 2), Math.round((h - side) / 2), side, side];
  }
  return [0, 0, w, h];
}
function controls() {
  $('classify').hidden = !$('cameraPanel').hidden;
  $('classify').disabled = busy || !ready || !selected;
  $('startCamera').hidden = Boolean(stream);
  $('startCamera').disabled = requesting || !ready;
  $('capture').hidden = $('stopCamera').hidden = !stream;
  $('capture').textContent = frozen ? 'Volver en vivo' : 'Fijar fotograma';
  $('centerGuide').hidden = !stream || mode !== 'segundo';
  $('centerGuide').setAttribute('aria-pressed', String(centerCrop));
  $('centerGuide').textContent = centerCrop ? 'Cuadro completo' : 'Encuadre central';
  $('cropFrozen').hidden = !stream || !frozen || mode !== 'segundo';
  $('cropFrozen').disabled = busy;
  $('cameraPlaceholder').hidden = Boolean(stream);
  $('videoStage').hidden = !stream;
  updateGuideBox();
  for (const id of ['clear','focusObject','wholePhoto']) $(id).disabled = busy;
  $('buttonText').textContent = busy ? 'Analizando…' : 'Clasificar residuo';
  $('buttonArrow').className = busy ? 'spinner' : '';
}
function stopCamera() {
  ++cameraRequest;
  requesting = false;
  clearTimeout(timer);
  pending = null;
  if (stream) {
    ++selectionVersion;
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  frozen = false;
  video.srcObject = null;
  controls();
}
function tab(which) {
  const upload = which === 'upload';
  if (upload === $('cameraPanel').hidden) return;
  ++selectionVersion;
  pending = null;
  if (upload) stopCamera();
  $('uploadPanel').hidden = !upload;
  $('cameraPanel').hidden = upload;
  $('fileInfo').hidden = !upload || !selected;
  for (const [id, active] of [['uploadTab',upload],['cameraTab',!upload]]) {
    $(id).classList.toggle('active',active);
    $(id).setAttribute('aria-selected',String(active));
    $(id).tabIndex = active ? 0 : -1;
  }
  resetResult();
  error();
  controls();
}
function choose(data, name) {
  const version = ++selectionVersion;
  const img = new Image();
  img.onload = () => {
    if (version !== selectionVersion) return;
    if (img.naturalWidth * img.naturalHeight > 16000000) return error('Reduce la resolución de la foto a menos de 16 megapíxeles.');
    selected = img;
    crop = null;
    $('wholePhoto').hidden = true;
    $('preview').src = data;
    $('preview').hidden = false;
    $('placeholder').hidden = true;
    $('drop').classList.add('has-image');
    $('fileName').textContent = name;
    $('fileInfo').hidden = false;
    resetResult();
    error();
    controls();
  };
  img.onerror = () => { if (version === selectionVersion) error('No se pudo abrir la imagen.'); };
  img.src = data;
}
function file(image) {
  if (!image) return;
  if (image.size > 8000000) return error('La imagen supera 8 MB.');
  if (!['image/jpeg','image/png','image/webp'].includes(image.type)) return error('Selecciona una imagen JPG, PNG o WebP.');
  const version = ++selectionVersion;
  pending = null;
  const reader = new FileReader();
  reader.onload = () => { if (version === selectionVersion) choose(reader.result,image.name); };
  reader.onerror = () => error('No se pudo leer el archivo.');
  reader.readAsDataURL(image);
}
function capture(source, rect, limit) {
  const [, , width, height] = rect;
  const scale = Math.min(1, limit/Math.max(width,height));
  frame.width = Math.max(1,Math.round(width*scale));
  frame.height = Math.max(1,Math.round(height*scale));
  view.drawImage(source,...rect,0,0,frame.width,frame.height);
  return view.getImageData(0,0,frame.width,frame.height);
}
function dispatch(pixels, origin) {
  busy = true;
  const {data:rgba,width,height} = pixels;
  worker.postMessage({type:'predict',rgba,width,height,mode,version:selectionVersion,origin},[rgba.buffer]);
  controls();
}
function analyzePhoto() {
  if (busy || !ready || !selected) return;
  error();
  $('resultStatus').textContent = 'Analizando…';
  try {
    dispatch(capture(selected,crop || [0,0,selected.naturalWidth,selected.naturalHeight],Infinity),'photo');
  } catch {
    busy = false;
    controls();
    error('No se pudo procesar la foto. Selecciona otra imagen.');
  }
}
function cameraLoop() {
  if (!stream) return;
  if (!busy && video.readyState >= 2 && (!frozen || pending)) {
    const origin = frozen ? 'frozen' : 'live';
    pending = null;
    try {
      dispatch(capture(video,cameraRect(),640),origin);
    } catch {
      stopCamera();
      error('No se pudo leer el fotograma de la cámara.');
      return;
    }
  }
  timer = setTimeout(cameraLoop,300);
}
async function startCamera() {
  if (!navigator.mediaDevices || !window.isSecureContext) {
    error('El navegador requiere un contexto seguro para la cámara. Usa el enlace local del README o sube una imagen.');
    return;
  }
  const request = ++cameraRequest;
  requesting = true;
  controls();
  error();
  try {
    const media = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});
    if (request !== cameraRequest) {
      media.getTracks().forEach(track => track.stop());
      return;
    }
    stream = media;
    ++selectionVersion;
    for (const track of stream.getTracks()) track.addEventListener('ended', () => {
      if (stream !== media) return;
      stopCamera();
      $('resultStatus').textContent = 'Cámara detenida';
      error('La cámara dejó de estar disponible.');
    });
    video.srcObject = stream;
    await video.play();
    if (request === cameraRequest) cameraLoop();
  } catch {
    if (request !== cameraRequest) return;
    stopCamera();
    error('No se pudo acceder a la cámara. Revisa el permiso del navegador o sube una imagen.');
  } finally {
    if (request === cameraRequest) requesting = false;
    controls();
  }
}
async function toggleFreeze() {
  if (!stream || video.readyState < 2) return;
  ++selectionVersion;
  frozen = !frozen;
  if (frozen) {
    video.pause();
    pending = {camera:true};
    $('resultStatus').textContent = 'Analizando fotograma fijo…';
  } else {
    pending = null;
    try { await video.play(); }
    catch { stopCamera(); error('No se pudo reanudar la cámara.'); }
  }
  controls();
}
function row(label, text) {
  const p = document.createElement('p');
  const strong = document.createElement('strong');
  strong.textContent = label + ' ';
  p.append(strong,text);
  return p;
}
function show({scores,details,origin,ms}) {
  displayed = origin;
  const best = scores.indexOf(Math.max(...scores)), name = model.classes[best];
  const percent = n => (100*n).toFixed(1) + ' %';
  const threshold = details ? Math.max(model.thresholds[best],payload.floor) : model.thresholds[best];
  const uniform = details && details.group.variation < payload.minimumVariation;
  const uncertain = scores[best] < threshold;
  $('label').textContent = uniform ? 'Escena con poca variación' : uncertain ? 'Posible '+name.toLowerCase() : name;
  $('score').textContent = uniform ? 'Prueba acercar el residuo o cambiar el fondo.' :
    (uncertain ? 'Predicción incierta · ' : 'Puntuación del modelo · ') + percent(scores[best]);
  $('resultIcon').innerHTML = uniform ? '↔' : (icons[name] || '');
  $('comparison').hidden = !details;
  if (details) {
    const old = details.initial.indexOf(Math.max(...details.initial)), group = details.group;
    $('comparison').replaceChildren(
      row('CNN inicial', model.classes[old]+' · '+percent(details.initial[old])),
      row('CNN de escenas',name+' · '+percent(scores[best])+' · umbral '+percent(threshold)),
      row('K-means', 'Grupo '+group.number+' · referencia: '+group.name+' · '+percent(group.reference)+' en validación'),
      row('Distancia cuadrática',group.distance.toFixed(3)+(group.distance > payload.distanceReference ? ' · sobre la referencia de validación' : ''))
    );
  }
  const bars = scores.map((score,i) => [model.classes[i],score]).sort((a,b) => b[1]-a[1]);
  $('bars').replaceChildren(...bars.map(([label,score]) => {
    const item = document.createElement('div');
    item.className = 'bar-row' + (label === name ? ' winner' : '');
    const labelRow = document.createElement('div');
    labelRow.className = 'bar-label';
    const text = document.createElement('b');
    text.textContent = label;
    labelRow.append(text,percent(score));
    const track = document.createElement('div'), fill = document.createElement('div');
    track.className = 'track';
    fill.className = 'fill';
    fill.style.width = percent(score).replace(' ','');
    track.append(fill);
    item.append(labelRow,track);
    return item;
  }));
  for (const card of document.querySelectorAll('.material')) {
    card.classList.toggle('predicted', !uniform && card.querySelector('b').textContent === name);
  }
  $('empty').hidden = true;
  $('result').hidden = false;
  $('resultStatus').textContent = origin === 'live' ? 'Analizando en vivo' : origin === 'frozen' ? 'Fotograma fijo' : 'Análisis completado';
  $('resultNote').textContent = (details ? 'El grupo describe similitud visual. ' : '') +
    'Procesado en '+(ms/1000).toFixed(2)+' s en este dispositivo.';
}
function init() {
  const url = URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}));
  worker = new Worker(url);
  worker.onmessage = ({data}) => {
    if (data.type === 'ready') {
      URL.revokeObjectURL(url);
      ready = true;
      $('status').textContent = 'Modelos listos · sin conexión';
    } else {
      busy = false;
      if (data.version === selectionVersion) {
        if (data.type === 'result') show(data);
        else {
          if (stream) stopCamera();
          resetResult();
          error('No se pudo completar el análisis. '+data.message);
        }
      }
      if (pending?.photo && !stream) {
        pending = null;
        analyzePhoto();
      }
    }
    controls();
  };
  worker.onerror = () => {
    URL.revokeObjectURL(url);
    busy = ready = false;
    stopCamera();
    $('status').textContent = 'Modelo no disponible';
    error('El navegador no pudo iniciar el motor local. Usa Chrome, Edge o Firefox.');
  };
  worker.postMessage({type:'init',scene:model.weights,initial:payload.initial,cluster:payload.cluster});
}
function toggleCenterGuide() {
  if (!stream || mode !== 'segundo') return;
  centerCrop = !centerCrop;
  ++selectionVersion;
  if (frozen) {
    pending = {camera:true};
    $('resultStatus').textContent = 'Analizando fotograma fijo…';
  }
  controls();
}
function cropFrozenFrame() {
  if (!stream || !frozen || video.videoWidth < 1 || busy) return;
  const c = document.createElement('canvas');
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  c.getContext('2d').drawImage(video,0,0);
  const data = c.toDataURL('image/jpeg',0.95);
  const version = ++selectionVersion;
  const img = new Image();
  img.onload = () => {
    if (version !== selectionVersion) return;
    selected = img;
    crop = null;
    $('wholePhoto').hidden = true;
    $('preview').src = data;
    $('preview').hidden = false;
    $('placeholder').hidden = true;
    $('drop').classList.add('has-image');
    $('fileName').textContent = 'Fotograma de cámara';
    tab('upload');
    centerX = 0.5;
    centerY = 0.5;
    $('cropSize').value = 60;
    drawCrop();
    $('cropDialog').showModal();
    $('cropView').focus();
  };
  img.onerror = () => error('No se pudo extraer el fotograma.');
  img.src = data;
}
for (const button of document.querySelectorAll('[data-mode]')) {
  button.onclick = () => {
    if (button.dataset.mode === mode) return;
    const refreshPhoto = (displayed === 'photo' || busy) && selected && $('cameraPanel').hidden;
    mode = button.dataset.mode;
    ++selectionVersion;
    for (const option of document.querySelectorAll('[data-mode]')) {
      option.classList.toggle('active',option === button);
      option.setAttribute('aria-pressed',String(option === button));
    }
    resetResult();
    if (stream && frozen) pending = {camera:true};
    if (refreshPhoto) {
      if (busy) pending = {photo:true};
      else analyzePhoto();
    }
    controls();
  };
}
$('file').onchange = e => file(e.target.files[0]);
$('drop').onkeydown = e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); }
};
for (const event of ['dragenter','dragover','dragleave','drop']) {
  $('drop').addEventListener(event,e => {
    e.preventDefault();
    $('drop').classList.toggle('hover',event === 'dragenter' || event === 'dragover');
    if (event === 'drop') file(e.dataTransfer.files[0]);
  });
}
$('clear').onclick = () => {
  ++selectionVersion;
  pending = null;
  selected = crop = null;
  $('preview').hidden = $('fileInfo').hidden = true;
  $('preview').removeAttribute('src');
  $('placeholder').hidden = false;
  $('drop').classList.remove('has-image');
  $('file').value = '';
  resetResult();
  error();
  controls();
};
$('uploadTab').onclick = () => tab('upload');
$('cameraTab').onclick = () => tab('camera');
$('classify').onclick = analyzePhoto;
$('startCamera').onclick = startCamera;
$('capture').onclick = toggleFreeze;
$('centerGuide').onclick = toggleCenterGuide;
$('cropFrozen').onclick = cropFrozenFrame;
video.addEventListener('loadedmetadata', updateGuideBox);
$('stopCamera').onclick = () => {
  stopCamera();
  $('resultStatus').textContent = 'Cámara detenida';
};
if (location.origin.startsWith('http://127.0.0.1:')) $('laboratory').hidden = false;
window.addEventListener('pagehide',stopCamera);
try { init(); }
catch { $('status').textContent = 'Modelo no disponible'; error('No se pudo iniciar el motor local.'); }
controls();
