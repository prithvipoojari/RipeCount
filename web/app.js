const $ = id => document.getElementById(id);
const viewer = $('viewer'), canvas = $('photoCanvas'), masks = $('masks');
const colors = ['#62eb79', '#ffbf29', '#ff5345'];
const palette = ['var(--green)', 'var(--yellow)', 'var(--red)'];
const grades = ['Unripe', 'Half-ripe', 'Ripe'];
const spanish = {
  how: 'Cómo funciona', bench: 'Evaluación', title: 'Análisis de tomates',
  subtitle: 'Sube una foto o elige un ejemplo para contar tomates y evaluar su madurez.',
  upload: 'Subir foto', samples: 'Ejemplos', view: 'Visor de fotos', overlay: 'Detecciones',
  original: 'Original', expand: 'Ampliar foto', processing: 'Analizando foto…',
  result: 'Resultados', tomatoes: 'Tomates', download: 'Descargar resultados',
  png: 'Foto anotada (PNG)', csv: 'Tabla de detecciones (CSV)', json: 'Cajas y máscaras (JSON)',
  tip: 'Selecciona un tomate para ver su predicción.', privacy: 'Las fotos se quedan en tu dispositivo',
  powered: 'Con', credits: 'Créditos y licencias', drop: 'Suelta aquí una foto de tomates', close: 'Cerrar',
};
const textNodes = [...document.querySelectorAll('[data-t]')].map(el => [el, el.textContent]);
const labelNodes = [...document.querySelectorAll('[data-label]')].map(el => [el, el.ariaLabel]);
let es = false, detections = [], selected = -1, filter = -1;
let worker, request = 0, ready = false, loading = true, errorKey = '';
const grade = cls => es ? ['Verde', 'Pintón', 'Maduro'][cls] : grades[cls];
const percent = score => Math.round(100 * score) + '%';
const icon = name => '<svg aria-hidden="true"><use href="#' + name + '"/></svg>';
const svgEl = tag => document.createElementNS('http://www.w3.org/2000/svg', tag);

function updateLanguage() {
  es = $('lang').value === 'es';
  document.documentElement.lang = es ? 'es' : 'en';
  $('langText').textContent = es ? 'ES' : 'EN';
  for (const [el, en] of textNodes) el.textContent = es ? spanish[el.dataset.t] : en;
  for (const [el, en] of labelNodes) el.ariaLabel = es ? spanish[el.dataset.label] : en;
  document.title = 'RipeCount · ' + document.querySelector('h1').textContent;
  $('navToggle').ariaLabel = es ? 'Menú' : 'Menu';
  document.querySelectorAll('.sample').forEach((el, i) => {
    el.ariaLabel = (es ? 'Ejemplo ' : 'Sample ') + (i + 1);
  });
  render();
}
$('lang').onchange = updateLanguage;

function fit() {
  const scale = Math.min(viewer.clientWidth / canvas.width, viewer.clientHeight / canvas.height);
  $('frame').style.width = canvas.width * scale + 'px';
  $('frame').style.height = canvas.height * scale + 'px';
}
new ResizeObserver(fit).observe(viewer);

function overlay(show) {
  viewer.classList.toggle('plain', !show);
  $('original').ariaPressed = String(!show);
  $('detected').ariaPressed = String(show);
  if (!show) selected = filter = -1;
  highlight();
}
$('original').onclick = () => overlay(false);
$('detected').onclick = () => overlay(true);
function expand() {
  const active = viewer.classList.toggle('expanded');
  $('expandBtn').innerHTML = icon(active ? 'cross' : 'expand');
  $('expandBtn').ariaLabel = active ? (es ? 'Cerrar' : 'Close') : (es ? 'Ampliar foto' : 'Expand photo');
  for (const el of document.querySelectorAll('header,.intro,aside,.results,footer')) el.inert = active;
  fit();
}
$('expandBtn').onclick = expand;

function pathData({polygons}) {
  return polygons.map(points => 'M' + points.join(' ') + 'Z').join('');
}

function drawOverlays() {
  masks.setAttribute('viewBox', '0 0 ' + canvas.width + ' ' + canvas.height);
  masks.replaceChildren();
  $('markers').replaceChildren();
  $('markers').classList.toggle('dense', detections.length > 16);
  detections.forEach((d, i) => {
    const path = svgEl('path');
    path.setAttribute('d', pathData(d));
    path.setAttribute('vector-effect', 'non-scaling-stroke');
    path.style.stroke = path.style.fill = colors[d.cls];
    const pin = document.createElement('button');
    pin.className = 'pin';
    pin.textContent = i + 1;
    pin.ariaLabel = '#' + (i + 1) + ' · ' + grade(d.cls) + ' · ' + percent(d.score);
    const [x1, y1, x2, y2] = d.box;
    pin.style.left = (x1 + x2) * 50 / canvas.width + '%';
    pin.style.top = (y1 + y2) * 50 / canvas.height + '%';
    path.onclick = pin.onclick = () => {
      selected = selected === i ? -1 : i;
      filter = -1;
      highlight();
    };
    masks.append(path);
    $('markers').append(pin);
  });
}

function highlight() {
  detections.forEach((d, i) => {
    const dim = (selected >= 0 && i !== selected) || (filter >= 0 && d.cls !== filter);
    const pin = $('markers').children[i], path = masks.children[i];
    pin.classList.toggle('dim', dim);
    pin.ariaPressed = String(i === selected);
    path.classList.toggle('dim', dim);
    path.style.fillOpacity = i === selected ? '.33' : '.12';
  });
  for (const el of document.querySelectorAll('[data-cls]')) {
    const on = Number(el.dataset.cls) === filter;
    if (el.tagName === 'BUTTON') el.ariaPressed = String(on);
    else el.style.opacity = filter < 0 || on ? 1 : .25;
  }
  const panel = $('inspection'), d = detections[selected];
  panel.hidden = !d;
  if (!d) return;
  panel.innerHTML = '<span class="dot" style="--dot:' + colors[d.cls] + '"></span>#' +
    (selected + 1) + ' · ' + grade(d.cls) + ' · ' + percent(d.score) +
    (es ? ' de confianza' : ' confidence') + '<button>' + icon('cross') + '</button>';
  panel.lastElementChild.ariaLabel = es ? 'Cerrar' : 'Close';
  panel.lastElementChild.onclick = () => {
    $('markers').children[selected].focus();
    selected = -1;
    highlight();
  };
}
masks.onclick = e => { if (e.target === masks) { selected = filter = -1; highlight(); } };

function results() {
  const n = detections.length;
  $('total').textContent = ready ? n : '–';
  $('unit').textContent = n === 1 ? (es ? 'Tomate' : 'Tomato') : (es ? 'Tomates' : 'Tomatoes');
  if (ready) $('status').textContent = n + ' ' + $('unit').textContent;
  if (ready && !n) {
    document.querySelector('#tip span').textContent = es ? 'Sin detecciones. Prueba con un primer plano.' :
      'No tomatoes detected. Try a closer photo.';
  } else document.querySelector('#tip span').textContent = es ? spanish.tip : 'Select a tomato to inspect its prediction.';
  $('grades').replaceChildren();
  $('donut').replaceChildren();
  const counts = [0, 0, 0];
  for (const d of detections) counts[d.cls]++;
  const gap = counts.filter(Boolean).length > 1 ? .8 : 0;
  let start = 0;
  for (const cls of [2, 1, 0]) {
    const share = n ? counts[cls] / n : 0;
    const row = document.createElement('button');
    row.className = 'grade';
    row.dataset.cls = cls;
    row.disabled = !counts[cls];
    row.innerHTML = '<span class="dot" style="--dot:' + palette[cls] + '"></span><span>' + grade(cls) +
      '</span><strong>' + (ready ? counts[cls] : '–') + '</strong><em>' + (ready ? percent(share) : '–') + '</em>';
    row.onclick = () => {
      filter = filter === cls ? -1 : cls;
      selected = -1;
      overlay(true);
    };
    $('grades').append(row);
    if (share || (!n && cls === 2)) {
      const arc = svgEl('circle');
      arc.setAttribute('cx', '100');
      arc.setAttribute('cy', '100');
      arc.setAttribute('r', '89');
      arc.style.stroke = n ? palette[cls] : 'var(--line)';
      if (n) {
        arc.setAttribute('pathLength', '100');
        arc.setAttribute('stroke-dasharray', Math.max(.1, share * 100 - gap) + ' 100');
        arc.setAttribute('stroke-dashoffset', -start - gap / 2);
        arc.dataset.cls = cls;
        arc.onclick = row.onclick;
        start += share * 100;
      }
      $('donut').append(arc);
    }
  }
}

function showError(key) {
  const messages = {
    file: es ? 'Elige una foto JPG, PNG o WebP de hasta 25 MB.' : 'Choose a valid JPG, PNG or WebP photo up to 25 MB.',
    load: es ? 'No se pudo cargar la foto. Prueba con otra.' : 'Couldn’t open that photo. Choose another image.',
    model: es ? 'No se pudo iniciar el detector. Vuelve a intentarlo con un navegador actualizado.' :
      'The detector couldn’t run. Check your connection and try again in an up-to-date browser.',
  };
  errorKey = key;
  $('error').hidden = !key;
  $('error').textContent = messages[key] || '';
}
function render() {
  $('busy').hidden = !loading;
  if (loading) {
    $('busyText').textContent = worker ? (es ? spanish.processing : 'Analyzing photo…') :
      (es ? 'Cargando el detector en tu dispositivo…' : 'Loading the detector on your device…');
  }
  $('exportBtn').disabled = !ready;
  if (!ready) exportMenu(false);
  viewer.ariaBusy = String(loading);
  results();
  drawOverlays();
  highlight();
  showError(errorKey);
}

function fail(key) {
  loading = ready = false;
  detections = [];
  errorKey = key;
  render();
}

function analyze(id, bitmap) {
  if (!worker) {
    worker = new Worker(new URL('./inference.js', import.meta.url), {type: 'module'});
    worker.onmessage = ({data}) => {
      if (data.id !== request) return;
      if (data.error) {
        console.error(data.error);
        fail('model');
        return;
      }
      detections = data.detections.sort((a, b) => (a.box[1] + a.box[3]) - (b.box[1] + b.box[3]));
      loading = false;
      ready = true;
      render();
    };
    worker.onerror = () => {
      worker.terminate();
      worker = null;
      fail('model');
    };
  }
  worker.postMessage({id, bitmap}, [bitmap]);
}

async function loadPhoto(file, sample, index = -1) {
  if (file && (!/^image\/(jpeg|png|webp)$/.test(file.type) || file.size > 25e6)) {
    showError('file');
    return;
  }
  const id = ++request;
  ready = false;
  loading = true;
  errorKey = '';
  detections = [];
  selected = filter = -1;
  document.querySelectorAll('.sample').forEach((el, i) => el.ariaPressed = String(i === index));
  render();
  overlay(true);
  const url = sample ? './samples/' + sample.file : URL.createObjectURL(file);
  const image = new Image();
  try {
    image.src = url;
    await image.decode();
    if (id !== request) return;
    const w = image.naturalWidth, h = sample?.height ?? image.naturalHeight;
    const scale = Math.min(1, 2048 / Math.max(w, h));
    canvas.width = Math.max(1, Math.round(w * scale));
    canvas.height = Math.max(1, Math.round(h * scale));
    const ctx = canvas.getContext('2d', {alpha: false});
    ctx.drawImage(image, 0, sample?.top ?? 0, w, h, 0, 0, canvas.width, canvas.height);
    fit();
  } catch {
    if (id === request) fail(sample ? 'load' : 'file');
    return;
  } finally {
    if (file) URL.revokeObjectURL(url);
  }
  try {
    const bitmap = await createImageBitmap(canvas);
    if (id === request) analyze(id, bitmap);
    else bitmap.close();
  } catch {
    if (id === request) fail('model');
  }
}

$('uploadBtn').onclick = () => $('file').click();
$('file').onchange = e => {
  const file = e.target.files[0];
  if (file) loadPhoto(file);
  e.target.value = '';
};
document.ondragover = e => {
  e.preventDefault();
  if (e.dataTransfer.types.includes('Files')) $('drop').hidden = false;
};
document.ondragleave = e => { if (!e.relatedTarget) $('drop').hidden = true; };
document.ondrop = e => {
  e.preventDefault();
  $('drop').hidden = true;
  if (e.dataTransfer.files.length) loadPhoto(e.dataTransfer.files[0]);
};

function exportMenu(open) {
  $('exports').hidden = !open;
  $('exportBtn').ariaExpanded = String(open);
}
$('exportBtn').onclick = () => exportMenu($('exports').hidden);
function download(blob, ext) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'ripecount.' + ext;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

function annotatedPhoto() {
  const output = document.createElement('canvas');
  output.width = canvas.width;
  output.height = canvas.height;
  const ctx = output.getContext('2d');
  ctx.drawImage(canvas, 0, 0);
  const size = Math.max(12, Math.min(canvas.width, canvas.height) / 39);
  ctx.lineWidth = size / 6;
  ctx.font = 'bold ' + size + 'px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  detections.forEach((d, i) => {
    const shape = new Path2D(pathData(d));
    ctx.strokeStyle = colors[d.cls];
    ctx.fillStyle = colors[d.cls] + '26';
    ctx.fill(shape);
    ctx.stroke(shape);
    const [x1, y1, x2, y2] = d.box;
    const label = (i + 1) + ' · ' + grade(d.cls);
    const width = ctx.measureText(label).width + size;
    const x = Math.max(width / 2, Math.min((x1 + x2) / 2, canvas.width - width / 2));
    const y = (y1 + y2) / 2;
    ctx.fillStyle = '#10261ee0';
    ctx.fillRect(x - width / 2, y - size * .85, width, size * 1.7);
    ctx.fillStyle = 'white';
    ctx.fillText(label, x, y);
  });
  output.toBlob(blob => download(blob, 'png'));
}

document.querySelectorAll('[data-download]').forEach(btn => btn.onclick = () => {
  exportMenu(false);
  const type = btn.dataset.download;
  if (type === 'png') return annotatedPhoto();
  const rows = detections.map(({cls, score, box, polygons}, i) =>
    ({id: i + 1, grade: grades[cls].toLowerCase(), score, box, polygons}));
  if (type === 'csv') {
    const csv = ['id,grade,confidence,x1,y1,x2,y2', ...rows.map(d =>
      [d.id, d.grade, d.score, ...d.box].join(','))].join('\r\n');
    download(new Blob([csv], {type: 'text/csv'}), type);
  } else {
    const data = {width: canvas.width, height: canvas.height, detections: rows};
    download(new Blob([JSON.stringify(data)], {type: 'application/json'}), type);
  }
});

function nav(open) {
  $('links').classList.toggle('open', open);
  $('navToggle').ariaExpanded = String(open);
}
$('navToggle').onclick = () => nav(!$('links').classList.contains('open'));
document.addEventListener('click', e => {
  if (!e.target.closest('.exporter')) exportMenu(false);
  if (!e.target.closest('#navToggle')) nav(false);
});
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape' || $('details').open) return;
  if (viewer.classList.contains('expanded')) expand();
  else if (!$('exports').hidden) { exportMenu(false); $('exportBtn').focus(); }
  else if ($('links').classList.contains('open')) { nav(false); $('navToggle').focus(); }
  else { selected = filter = -1; highlight(); }
});

function dialogContent(page) {
  const github = 'https://github.com/prithvipoojari/RipeCount';
  const link = (url, name) => '<a target="_blank" rel="noopener" href="' + url + '">' + name + '</a>';
  if (page === 'how') return es ?
    '<h3>Elige una foto</h3><p>Usa un ejemplo o una foto JPG, PNG o WebP de hasta 25 MB. El navegador descarga el modelo y procesa la imagen en tu dispositivo.</p>' +
    '<h3>Revisa las detecciones</h3><p>YOLO11n-seg analiza una imagen de 640 × 640 píxeles y dibuja un contorno por tomate con una confianza mínima del 35 %. Selecciona un número para ver la confianza o un grado para destacar ese grupo.</p>' +
    '<h3>Comprueba el recuento</h3><p>El color visible ayuda a estimar la madurez. Las hojas, las sombras y los racimos densos pueden ocultar frutos o cambiar su apariencia. Las descargas incluyen todas las detecciones.</p>' :
    '<h3>Choose a photo</h3><p>Try a sample or open a JPG, PNG or WebP up to 25 MB. Your browser downloads the detector and processes the image on your device.</p>' +
    '<h3>Inspect the outlines</h3><p>YOLO11n-seg analyzes a 640 × 640 image and outlines tomatoes with a confidence score of at least 35%. Select a number to see its score, or a grade to highlight that group.</p>' +
    '<h3>Check the count</h3><p>Ripeness is an estimate based on visible appearance. Leaves, shadows and crowded clusters can hide fruit or change how it looks. Downloads include all detections.</p>';
  if (page === 'benchmark') return '<p>' + (es ?
    'En 161 fotos de LaboroTomato con 1.996 tomates etiquetados, YOLO acertó el recuento exacto en 52 fotos.' :
    'On 161 LaboroTomato photos with 1,996 labeled tomatoes, YOLO counted exactly right in 52 photos.') +
    '</p><table><thead><tr>' + (es ? '<th>Modelo</th><th>Error</th><th>Acuerdo</th><th>Mediana</th>' :
      '<th>Model</th><th>Error</th><th>Agreement</th><th>Median</th>') +
    '</tr></thead><tbody><tr><td>YOLO11n-seg</td><td>2.25</td><td>94.2%</td><td>39 ms</td></tr>' +
    '<tr><td>Qwen3-VL 4B</td><td>4.09</td><td>76.1%</td><td>3.14 s</td></tr>' +
    '<tr><td>YOLO + Qwen</td><td>2.25</td><td>86.8%</td><td>1.18 s</td></tr></tbody></table><p>' +
    (es ? 'El error es la diferencia absoluta media en tomates por foto. El acuerdo compara los grados de frutos emparejados con una IoU de al menos 0,5. YOLO coincidió en 1.507 de 1.600 pares.' :
      'Error is the mean absolute count difference per photo. Grade agreement covers one-to-one box matches at IoU ≥ 0.5. YOLO agreed on 1,507 of 1,600 matched tomatoes.') +
    '</p><p>' + (es ? 'Las medianas se midieron en una GPU RTX 4060 de portátil con 8 GB tras el calentamiento. El tiempo híbrido suma las dos etapas. La velocidad del navegador varía. Esta prueba solo evalúa el modelo local de 4B como alternativa.' :
      'Median times are for a warmed-up RTX 4060 Laptop GPU with 8 GB. The hybrid time sums two stages. Browser speeds vary. This comparison covers one small local vision-language model. Gemini was not tested.') +
    '</p>' + link(github + '#yolo11n-seg-and-qwen3-vl-4b-on-an-8-gb-laptop-gpu', es ? 'Ver el experimento' : 'See the full experiment');
  return '<p>' + link('https://github.com/laboroai/LaboroTomato', 'LaboroTomato') +
    ' © 2020 Laboro.AI Inc. · ' + link('https://creativecommons.org/licenses/by-nc-sa/4.0/', 'CC BY-NC-SA 4.0') +
    '</p><p>' + (es ? 'Las fotos de ejemplo están recortadas y redimensionadas. Las adaptaciones se comparten con la misma licencia para uso no comercial.' :
      'Sample photos are cropped and resized. The adaptations are shared under the same license for noncommercial use.') +
    '</p><p>' + link(github, es ? 'Código de RipeCount' : 'RipeCount source') + ' · ' +
    link('./licenses/ultralytics.txt', 'Ultralytics YOLO · AGPL-3.0') + '</p><p>' +
    link('./licenses/ort-LICENSE', 'ONNX Runtime') + ' · ' + link('./licenses/ort-ThirdPartyNotices.txt', es ? 'Avisos de terceros' : 'Third-party notices') +
    ' · ' + link('./licenses/dm-sans.txt', 'DM Sans') + '</p>';
}
document.querySelectorAll('[data-dialog]').forEach(btn => btn.onclick = () => {
  const key = btn.dataset.dialog;
  const label = document.querySelector('[data-t="' + (key === 'benchmark' ? 'bench' : key) + '"]').textContent;
  $('content').innerHTML = '<h2 id="detailTitle">' + label + '</h2>' + dialogContent(key);
  $('details').showModal();
});
$('close').onclick = () => $('details').close();
$('details').onclick = e => { if (e.target === $('details')) $('details').close(); };

async function init() {
  try {
    const samples = await (await fetch('./samples.json')).json();
    for (const [i, item] of samples.entries()) {
      const button = document.createElement('button');
      button.className = 'sample';
      const img = document.createElement('img');
      img.alt = '';
      img.src = './samples/' + item.file;
      button.append(img);
      button.insertAdjacentHTML('beforeend', '<i>' + icon('check') + '</i>');
      button.onclick = () => loadPhoto(null, item, i);
      $('samples').append(button);
    }
    updateLanguage();
    if (!request) await loadPhoto(null, samples[0], 0);
  } catch {
    if (!request) fail('load');
  }
}
init();
