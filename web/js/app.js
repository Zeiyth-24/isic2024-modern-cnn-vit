import { SquareCropper, createCenterSquareCanvas } from "./cropper.js";
import {
  classifyRiskBand,
  computeUglyDucklingStats,
  probeOnnxModel,
  renderHeatmapOverlay,
  runVisionInference
} from "./inference.js";

const tabButtons = Array.from(document.querySelectorAll("[role='tab']"));
const tabPanels = Array.from(document.querySelectorAll("[role='tabpanel']"));
const engineStatusEl = document.getElementById("engineStatus");
const engineStatusText = document.getElementById("engineStatusText");
const modeNoticeEl = document.getElementById("modeNotice");

// Single lesion controls
const singleFileInput = document.getElementById("singleFileInput");
const cameraFileInput = document.getElementById("cameraFileInput");
const uploadBtn = document.getElementById("uploadBtn");
const cameraBtn = document.getElementById("cameraBtn");
const zoomSlider = document.getElementById("zoomSlider");
const zoomValueLabel = document.getElementById("zoomValueLabel");
const resetCropBtn = document.getElementById("resetCropBtn");
const analyzeBtn = document.getElementById("analyzeBtn");
const cropCanvas = document.getElementById("cropCanvas");
const emptyResultState = document.getElementById("emptyResultState");
const resultView = document.getElementById("resultView");
const riskScoreValue = document.getElementById("riskScoreValue");
const riskBadge = document.getElementById("riskBadge");
const engineMetaLine = document.getElementById("engineMetaLine");
const origCropPreview = document.getElementById("origCropPreview");
const camOverlayCanvas = document.getElementById("camOverlayCanvas");
const camOpacitySlider = document.getElementById("camOpacitySlider");
const camOpacityLabel = document.getElementById("camOpacityLabel");
const featureBreakdownBody = document.getElementById("featureBreakdownBody");
const downloadReportBtn = document.getElementById("downloadReportBtn");

// Optional clinical context
const ageInput = document.getElementById("ageInput");
const siteInput = document.getElementById("siteInput");
const diameterInput = document.getElementById("diameterInput");

// Ugly Duckling controls
const ducklingFileInput = document.getElementById("ducklingFileInput");
const ducklingUploadBtn = document.getElementById("ducklingUploadBtn");
const ducklingClearBtn = document.getElementById("ducklingClearBtn");
const ducklingCompareBtn = document.getElementById("ducklingCompareBtn");
const ducklingPreviewGrid = document.getElementById("ducklingPreviewGrid");
const ducklingResultArea = document.getElementById("ducklingResultArea");

let runtimeState = { mode: "preview", meta: null, session: null, ort: null };
let lastSingleResult = null;
let lastCroppedCanvas = null;
let ducklingFiles = [];

const cropper = new SquareCropper(cropCanvas, () => {
  analyzeBtn.disabled = !cropper.hasImage();
  zoomSlider.value = "1.0";
  zoomValueLabel.textContent = "1.0x";
});

function switchTab(targetId) {
  tabButtons.forEach((btn) => {
    const selected = btn.getAttribute("aria-controls") === targetId;
    btn.setAttribute("aria-selected", String(selected));
    btn.tabIndex = selected ? 0 : -1;
  });
  tabPanels.forEach((panel) => {
    panel.hidden = panel.id !== targetId;
  });
}

tabButtons.forEach((btn, idx) => {
  btn.addEventListener("click", () => switchTab(btn.getAttribute("aria-controls")));
  btn.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      const next = tabButtons[(idx + 1) % tabButtons.length];
      next.focus();
      switchTab(next.getAttribute("aria-controls"));
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      const prev = tabButtons[(idx - 1 + tabButtons.length) % tabButtons.length];
      prev.focus();
      switchTab(prev.getAttribute("aria-controls"));
    }
  });
});

function loadFileIntoImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

async function handleSingleImageSelection(file) {
  if (!file) return;
  const img = await loadFileIntoImage(file);
  cropper.setImage(img);
}

uploadBtn.addEventListener("click", () => singleFileInput.click());
cameraBtn.addEventListener("click", () => cameraFileInput.click());
singleFileInput.addEventListener("change", (e) => handleSingleImageSelection(e.target.files[0]));
cameraFileInput.addEventListener("change", (e) => handleSingleImageSelection(e.target.files[0]));

zoomSlider.addEventListener("input", () => {
  const z = Number(zoomSlider.value);
  zoomValueLabel.textContent = `${z.toFixed(1)}x`;
  cropper.setZoom(z);
});

resetCropBtn.addEventListener("click", () => {
  cropper.reset();
  zoomSlider.value = "1.0";
  zoomValueLabel.textContent = "1.0x";
});

function renderCamSlider() {
  if (!lastSingleResult || !lastCroppedCanvas) return;
  const opacity = Number(camOpacitySlider.value) / 100;
  camOpacityLabel.textContent = `${camOpacitySlider.value}%`;
  renderHeatmapOverlay(
    camOverlayCanvas,
    lastCroppedCanvas,
    lastSingleResult.heatmap,
    lastSingleResult.heatmapWidth,
    lastSingleResult.heatmapHeight,
    opacity
  );
}

camOpacitySlider.addEventListener("input", renderCamSlider);

analyzeBtn.addEventListener("click", async () => {
  if (!cropper.hasImage()) return;
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Menganalisis...";
  try {
    const targetSize = runtimeState.meta?.input_size?.[1] || 224;
    const cropped = cropper.exportCroppedCanvas(targetSize);
    lastCroppedCanvas = cropped;
    lastSingleResult = await runVisionInference(cropped, runtimeState);

    const origCtx = origCropPreview.getContext("2d");
    origCtx.clearRect(0, 0, origCropPreview.width, origCropPreview.height);
    origCtx.drawImage(cropped, 0, 0, origCropPreview.width, origCropPreview.height);
    renderCamSlider();

    const band = classifyRiskBand(lastSingleResult.score, runtimeState.mode);
    riskScoreValue.textContent =
      runtimeState.mode === "onnx"
        ? `${(lastSingleResult.score * 100).toFixed(2)}%`
        : `${(lastSingleResult.score * 100).toFixed(1)} / 100`;
    riskBadge.dataset.level = band.level;
    riskBadge.textContent = band.label;

    const contextNotes = [
      ageInput.value ? `Usia ${ageInput.value} thn` : null,
      siteInput.value ? `Lokasi ${siteInput.value}` : null,
      diameterInput.value ? `Diameter ~${diameterInput.value} mm` : null
    ]
      .filter(Boolean)
      .join(" | ");

    engineMetaLine.textContent = `${lastSingleResult.engineLabel} | Latensi ${lastSingleResult.latencyMs.toFixed(1)} ms${contextNotes ? ` | ${contextNotes}` : ""}`;

    const f = lastSingleResult.features;
    const rows = [
      ["Asimetri Sumbu (Horizontal)", f.asymmetry.toFixed(3), "Mendekati 0 lebih simetris"],
      ["Ketidakteraturan Tepi (Sobel)", f.borderIrregularity.toFixed(3), "Gradien intensitas di batas lesi"],
      ["Kontras Warna vs Kulit Sekitar", f.colorContrast.toFixed(3), "Jarak RGB pusat lesi terhadap tepi kulit"],
      ["Delta Luminansi (L-Delta)", f.luminanceDelta.toFixed(3), "Perbedaan gelap-terang lesi vs kulit"]
    ];
    featureBreakdownBody.innerHTML = rows
      .map(
        ([label, val, note]) =>
          `<tr><td>${label}</td><td class="mono">${val}</td><td>${note}</td></tr>`
      )
      .join("");

    emptyResultState.hidden = true;
    resultView.hidden = false;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analisis Lesi";
  }
});

downloadReportBtn.addEventListener("click", () => {
  if (!lastSingleResult || !lastCroppedCanvas) return;
  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = 760;
  exportCanvas.height = 420;
  const ctx = exportCanvas.getContext("2d");

  ctx.fillStyle = "#F8F7F4";
  ctx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);
  ctx.fillStyle = "#181A1B";
  ctx.font = "bold 20px sans-serif";
  ctx.fillText("ISIC 2024 — Ringkasan Skrining Lesi Kulit (Edukasi/Riset)", 24, 38);
  ctx.font = "13px monospace";
  ctx.fillStyle = "#4A5056";
  ctx.fillText(engineMetaLine.textContent, 24, 62);

  ctx.drawImage(origCropPreview, 24, 86, 224, 224);
  ctx.drawImage(camOverlayCanvas, 268, 86, 224, 224);

  ctx.fillStyle = "#181A1B";
  ctx.font = "13px sans-serif";
  ctx.fillText("Crop Input 224x224", 24, 332);
  ctx.fillText("Peta Fokus (CAM / Saliency)", 268, 332);

  ctx.font = "bold 18px sans-serif";
  ctx.fillText(`Skor: ${riskScoreValue.textContent}`, 516, 112);
  ctx.font = "14px sans-serif";
  ctx.fillText(riskBadge.textContent, 516, 140);

  const f = lastSingleResult.features;
  const lines = [
    `Asimetri: ${f.asymmetry.toFixed(3)}`,
    `Tepi (Sobel): ${f.borderIrregularity.toFixed(3)}`,
    `Kontras Warna: ${f.colorContrast.toFixed(3)}`,
    `Delta Luminansi: ${f.luminanceDelta.toFixed(3)}`
  ];
  lines.forEach((txt, idx) => {
    ctx.fillText(txt, 516, 182 + idx * 24);
  });

  ctx.fillStyle = "#4A5056";
  ctx.font = "12px sans-serif";
  ctx.fillText("Catatan: Hasil untuk riset/edukasi, bukan pengganti diagnosis dokter.", 24, 392);

  const link = document.createElement("a");
  link.download = "isic2024-hasil-skrining.png";
  link.href = exportCanvas.toDataURL("image/png");
  link.click();
});

// Ugly Duckling Multi-Lesion Comparison
function renderDucklingUploadGrid() {
  ducklingCompareBtn.disabled = ducklingFiles.length < 2;
  ducklingClearBtn.disabled = ducklingFiles.length === 0;
  ducklingPreviewGrid.innerHTML = "";

  ducklingFiles.forEach((entry, idx) => {
    const card = document.createElement("div");
    card.className = "duckling-item";

    const imgEl = document.createElement("img");
    imgEl.src = entry.previewUrl;
    imgEl.alt = `Sampel bintik ${idx + 1}`;

    const titleEl = document.createElement("div");
    titleEl.className = "duckling-item-title";
    titleEl.textContent = `${idx + 1}. ${entry.file.name}`;

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn btn-secondary";
    removeBtn.textContent = "Hapus";
    removeBtn.addEventListener("click", () => {
      URL.revokeObjectURL(entry.previewUrl);
      ducklingFiles.splice(idx, 1);
      renderDucklingUploadGrid();
    });

    card.append(imgEl, titleEl, removeBtn);
    ducklingPreviewGrid.append(card);
  });
}

ducklingUploadBtn.addEventListener("click", () => ducklingFileInput.click());
ducklingFileInput.addEventListener("change", (e) => {
  const chosen = Array.from(e.target.files || []).slice(0, 6 - ducklingFiles.length);
  chosen.forEach((file) => {
    ducklingFiles.push({ file, previewUrl: URL.createObjectURL(file) });
  });
  ducklingFileInput.value = "";
  renderDucklingUploadGrid();
});

ducklingClearBtn.addEventListener("click", () => {
  ducklingFiles.forEach((entry) => URL.revokeObjectURL(entry.previewUrl));
  ducklingFiles = [];
  renderDucklingUploadGrid();
  ducklingResultArea.innerHTML = `<div class="empty-state"><strong>Belum ada perbandingan dijalankan</strong>Unggah minimal 2 foto bintik kulit dari tubuh yang sama, lalu klik "Bandingkan Semua Bintik" untuk menghitung Z-Score Ugly Duckling.</div>`;
});

ducklingCompareBtn.addEventListener("click", async () => {
  if (ducklingFiles.length < 2) return;
  ducklingCompareBtn.disabled = true;
  ducklingCompareBtn.textContent = "Membandingkan...";

  try {
    const targetSize = runtimeState.meta?.input_size?.[1] || 224;
    const evaluated = [];
    for (let i = 0; i < ducklingFiles.length; i += 1) {
      const entry = ducklingFiles[i];
      const img = await loadFileIntoImage(entry.file);
      const sqCanvas = createCenterSquareCanvas(img, targetSize);
      const res = await runVisionInference(sqCanvas, runtimeState);
      evaluated.push({ index: i + 1, name: entry.file.name, previewUrl: entry.previewUrl, result: res });
    }

    const { mean, std, rankedItems } = computeUglyDucklingStats(evaluated);
    const topDuckling = rankedItems[0];

    const rowsHtml = rankedItems
      .map((item, rankIdx) => {
        const isTop = rankIdx === 0;
        const scoreStr =
          runtimeState.mode === "onnx"
            ? `${(item.result.score * 100).toFixed(2)}%`
            : `${(item.result.score * 100).toFixed(1)}`;
        return `
          <tr>
            <td class="mono">#${rankIdx + 1}</td>
            <td>${item.name}</td>
            <td class="mono">${scoreStr}</td>
            <td class="mono">${item.zScore >= 0 ? "+" : ""}${item.zScore.toFixed(2)} SD</td>
            <td class="mono">${item.pctRank.toFixed(0)}%</td>
            <td>${isTop ? "Kandidat Ugly Duckling Teratas" : "Dalam variasi normal pasien"}</td>
          </tr>`;
      })
      .join("");

    ducklingResultArea.innerHTML = `
      <div class="mode-notice" data-mode="${runtimeState.mode}">
        <strong>Kandidat Paling Mencolok: ${topDuckling.name}</strong> — berada <strong>${topDuckling.zScore >= 0 ? "+" : ""}${topDuckling.zScore.toFixed(2)} standar deviasi</strong> dari rata-rata bintik lain yang dibandingkan (mean=${(mean * 100).toFixed(2)}, std=${(std * 100).toFixed(2)}).
      </div>
      <table class="metrics-table">
        <thead>
          <tr>
            <th>Peringkat</th>
            <th>Sampel Lesi</th>
            <th>Skor</th>
            <th>Patient Z-Score</th>
            <th>Persentil</th>
            <th>Interpretasi Relatif</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>`;
  } finally {
    ducklingCompareBtn.disabled = false;
    ducklingCompareBtn.textContent = "Bandingkan Semua Bintik";
  }
});

async function initApp() {
  runtimeState = await probeOnnxModel();
  engineStatusEl.dataset.mode = runtimeState.mode;
  modeNoticeEl.dataset.mode = runtimeState.mode;

  if (runtimeState.mode === "onnx") {
    const modelLabel = runtimeState.meta.run_name || runtimeState.meta.model_name;
    engineStatusText.textContent = `ONNX Aktif: ${modelLabel}`;
    modeNoticeEl.innerHTML = `<strong>Model Neural ONNX Aktif (${modelLabel}):</strong> Inferensi & Class Activation Map (CAM) berjalan langsung di browser Anda (biaya server Rp 0, foto tidak dikirim ke server).`;
  } else {
    engineStatusText.textContent = "Mode Preview ABCD (Non-Neural)";
    modeNoticeEl.innerHTML = `<strong>Mode Preview Citra ABCD:</strong> Bobot <code>web/models/isic2024_vision.onnx</code> belum diunggah. Skor dan peta fokus dihitung langsung dari fitur morfologi piksel (asimetri, tepi Sobel, kontras warna)—bukan prediksi jaringan saraf terlatih.`;
  }

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch((err) => {
      console.warn("Service worker registration skipped:", err);
    });
  }
}

initApp();
