(() => {
"use strict";
function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function recalibratePriorOdds(prob, trainPrior, truePrior) {
  const eps = 1e-6;
  const p = Math.max(eps, Math.min(1.0 - eps, prob));
  const modelOdds = p / (1.0 - p);
  const trainOdds = trainPrior / (1.0 - trainPrior);
  const trueOdds = truePrior / (1.0 - truePrior);
  const adjOdds = modelOdds * (trueOdds / trainOdds);
  return adjOdds / (1.0 + adjOdds);
}


const cdn = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
async function loadModel() {
  let meta, model;
  if(location.protocol==="file:" && !window.DermaEmbedded) {
    await new Promise((resolve,reject)=>{
      const file=document.createElement("script");
      file.src="./models/local-bundle.js";
      file.onload=resolve;
      file.onerror=()=>{
        document.getElementById("openHelp").hidden=false;
        reject(new Error("Paket lokal tidak ditemukan"));
      };
      document.head.append(file);
    });
  }
  if (window.DermaEmbedded) {
    meta = window.DermaEmbedded.meta;
    const raw = atob(window.DermaEmbedded.weights);
    model = new Uint8Array(raw.length);
    for (let i=0;i<raw.length;i++) model[i]=raw.charCodeAt(i);
  } else {
    const response = await fetch("./models/model_meta.json",{cache:"no-cache"});
    if (!response.ok) throw new Error("Metadata model tidak tersedia");
    meta = await response.json();
    model = "./models/isic2024_vision.onnx";
  }
  if (meta.input_size?.join(",")!=="3,224,224" || !(meta.train_prior>0 && meta.train_prior<1 && meta.true_prior>0 && meta.true_prior<1)) throw new Error("Metadata model tidak sesuai");
  const ort = await import(cdn+"ort.min.mjs");
  ort.env.wasm.wasmPaths = cdn;
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(model, {executionProviders:["wasm"]});
  return {meta,session,ort};
}
function pixelSummary(canvas) {
  const t0 = performance.now();
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext("2d");
  const { data } = ctx.getImageData(0, 0, w, h);

  // Separate inner lesion zone vs outer skin ring to measure color/luminance delta
  let innerCount = 0;
  let outerCount = 0;
  let innerR = 0;
  let innerG = 0;
  let innerB = 0;
  let outerR = 0;
  let outerG = 0;
  let outerB = 0;

  const luma = new Float32Array(w * h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = (y * w + x) * 4;
      const r = data[idx] / 255.0;
      const g = data[idx + 1] / 255.0;
      const b = data[idx + 2] / 255.0;
      luma[y * w + x] = 0.2126 * r + 0.7152 * g + 0.0722 * b;

      const dx = (x - w / 2) / (w * 0.5);
      const dy = (y - h / 2) / (h * 0.5);
      const dist = Math.hypot(dx, dy);
      if (dist <= 0.45) {
        innerR += r;
        innerG += g;
        innerB += b;
        innerCount += 1;
      } else if (dist >= 0.72) {
        outerR += r;
        outerG += g;
        outerB += b;
        outerCount += 1;
      }
    }
  }

  innerR /= Math.max(1, innerCount);
  innerG /= Math.max(1, innerCount);
  innerB /= Math.max(1, innerCount);
  outerR /= Math.max(1, outerCount);
  outerG /= Math.max(1, outerCount);
  outerB /= Math.max(1, outerCount);

  const colorContrast = Math.hypot(innerR - outerR, innerG - outerG, innerB - outerB);
  const innerLuma = 0.2126 * innerR + 0.7152 * innerG + 0.0722 * innerB;
  const outerLuma = 0.2126 * outerR + 0.7152 * outerG + 0.0722 * outerB;
  const lumaDelta = Math.abs(outerLuma - innerLuma);

  // Horizontal & vertical symmetry error inside central square
  let symDiff = 0;
  let symCount = 0;
  const pad = Math.floor(w * 0.15);
  for (let y = pad; y < h - pad; y += 1) {
    for (let x = pad; x < w / 2; x += 1) {
      const mirrorX = w - 1 - x;
      symDiff += Math.abs(luma[y * w + x] - luma[y * w + mirrorX]);
      symCount += 1;
    }
  }
  const asymmetryScore = Math.min(1.0, (symDiff / Math.max(1, symCount)) * 4.5);

  // Sobel edge gradient energy + spatial saliency map
  const heatmap = new Float32Array(w * h);
  let edgeSum = 0;
  let maxHeat = 1e-6;

  for (let y = 1; y < h - 1; y += 1) {
    for (let x = 1; x < w - 1; x += 1) {
      const gx =
        -luma[(y - 1) * w + (x - 1)] +
        luma[(y - 1) * w + (x + 1)] -
        2 * luma[y * w + (x - 1)] +
        2 * luma[y * w + (x + 1)] -
        luma[(y + 1) * w + (x - 1)] +
        luma[(y + 1) * w + (x + 1)];
      const gy =
        -luma[(y - 1) * w + (x - 1)] -
        2 * luma[(y - 1) * w + x] -
        luma[(y - 1) * w + (x + 1)] +
        luma[(y + 1) * w + (x - 1)] +
        2 * luma[(y + 1) * w + x] +
        luma[(y + 1) * w + (x + 1)];
      const edgeMag = Math.hypot(gx, gy);

      const idx = (y * w + x) * 4;
      const r = data[idx] / 255.0;
      const g = data[idx + 1] / 255.0;
      const b = data[idx + 2] / 255.0;
      const skinDiff = Math.hypot(r - outerR, g - outerG, b - outerB);

      const sal = 0.55 * skinDiff + 0.45 * Math.min(1.0, edgeMag);
      heatmap[y * w + x] = sal;
      if (sal > maxHeat) maxHeat = sal;

      const dx = (x - w / 2) / (w * 0.5);
      const dy = (y - h / 2) / (h * 0.5);
      if (Math.hypot(dx, dy) <= 0.65) {
        edgeSum += edgeMag;
      }
    }
  }

  for (let i = 0; i < heatmap.length; i += 1) {
    heatmap[i] /= maxHeat;
  }

  const borderIrregularity = Math.min(1.0, (edgeSum / (w * h * 0.42)) * 2.4);
  const latencyMs = performance.now() - t0;

  return {
    engineLabel: "Indikator piksel",
    latencyMs,
    heatmap,
    heatmapWidth: w,
    heatmapHeight: h,
    features: {
      asymmetry: asymmetryScore,
      borderIrregularity,
      colorContrast: Math.min(1.0, colorContrast * 1.9),
      luminanceDelta: lumaDelta
    }
  };
}


async function infer(canvas,runtime) {
  if (!runtime?.session) throw new Error("Model belum tersedia");
  const t0 = performance.now();
  const { meta, session, ort } = runtime;
  const [, height, width] = meta.input_size;

  const resizedCanvas = document.createElement("canvas");
  resizedCanvas.width = width;
  resizedCanvas.height = height;
  const rCtx = resizedCanvas.getContext("2d");
  rCtx.drawImage(canvas, 0, 0, width, height);
  const { data } = rCtx.getImageData(0, 0, width, height);

  const hw = height * width;
  const floatData = new Float32Array(3 * hw);
  const [meanR, meanG, meanB] = meta.mean;
  const [stdR, stdG, stdB] = meta.std;

  for (let i = 0; i < hw; i += 1) {
    const px = i * 4;
    floatData[i] = (data[px] / 255.0 - meanR) / stdR;
    floatData[hw + i] = (data[px + 1] / 255.0 - meanG) / stdG;
    floatData[2 * hw + i] = (data[px + 2] / 255.0 - meanB) / stdB;
  }

  const inputTensor = new ort.Tensor("float32", floatData, [1, 3, height, width]);
  const outputs = await session.run({ image: inputTensor });
  const logit = outputs.logits.data[0];
  const rawProb = sigmoid(logit);
  const calibratedProb = recalibratePriorOdds(rawProb, meta.train_prior, meta.true_prior);


  if(!Number.isFinite(logit) || !Number.isFinite(calibratedProb)) throw new Error("Skor tidak tersedia");
  // The exported 960-channel feature map is not the input to this 1280-channel classifier.
  // Never label the independent edge/colour visualization as a model explanation.
  return {score:calibratedProb,latencyMs:performance.now()-t0,model:meta.run_name||meta.model_name};
}
function renderHeatmapOverlay(targetCanvas, baseCanvas, heatmap, hmW, hmH, opacity = 0.52) {
  const outW = targetCanvas.width;
  const outH = targetCanvas.height;
  const ctx = targetCanvas.getContext("2d");
  ctx.clearRect(0, 0, outW, outH);
  ctx.drawImage(baseCanvas, 0, 0, outW, outH);

  if (opacity <= 0.01) return;

  const hmCanvas = document.createElement("canvas");
  hmCanvas.width = hmW;
  hmCanvas.height = hmH;
  const hmCtx = hmCanvas.getContext("2d");
  const imgData = hmCtx.createImageData(hmW, hmH);

  for (let i = 0; i < hmW * hmH; i += 1) {
    const v = Math.max(0, Math.min(1, heatmap[i]));
    const px = i * 4;
    imgData.data[px] = Math.round(Math.min(1, v * 1.9) * 235);
    imgData.data[px + 1] = Math.round(Math.max(0, 1 - Math.abs(v - 0.55) * 2.1) * 195);
    imgData.data[px + 2] = Math.round(Math.max(0, (1 - v) * 1.35) * 175);
    imgData.data[px + 3] = Math.round(v * 255);
  }
  hmCtx.putImageData(imgData, 0, 0);

  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(hmCanvas, 0, 0, outW, outH);
  ctx.restore();
}


function scoreText(value) {
  if (!Number.isFinite(value)) return "—";
  if (value>0 && value<.00001) return "<0,00001";
  if (value<1 && value>.99999) return ">0,99999";
  return value.toFixed(5).replace(".",",");
}
function statistics(rows) {
  const n=rows.length;
  const average=rows.reduce((a,b)=>a+b.score,0)/n;
  const sd=Math.sqrt(rows.reduce((sum,b)=>sum+(b.score-average)**2,0)/n);
  if(n<3||!sd||new Set(rows.map(row=>scoreText(row.score))).size<2) return [];
  return rows.map(row=>({
    label:row.label,
    z:(row.score-average)/sd,
    pct:100*rows.filter(other=>other.score<=row.score).length/n
  }));
}
function compareScores(items) {
  const sorted=[...items].sort((a,b)=>b.score-a.score);
  const labels=sorted.map(row=>scoreText(row.score));
  return {
    sorted,
    tied:labels[0]===labels[1],
    allEqual:new Set(labels).size===1
  };
}
Object.assign(window.Derma,{loadModel, pixelSummary, infer, renderHeatmapOverlay, scoreText, compareScores, statistics, recalibratePriorOdds});
})();
