export const QUALITY_THRESHOLDS = Object.freeze({
  minBlurScore: 40.0,
  maxGlareRatio: 0.15,
  glarePixelThreshold: 248,
  analysisMaxDim: 640,
});

const DEFECT_LABELS = Object.freeze({
  whitening: "Вайтнинг (беление)",
  corner_wear: "Износ угла",
  edge_wear: "Износ края",
  scratch: "Царапина",
  print_line: "Print line",
  dent: "Вмятина",
  crease: "Залом",
  stain: "Пятно",
});

const ROI_RECOMMENDATIONS = Object.freeze({
  send_to_grade: {
    icon: "✅",
    label: "Отправлять на грейдинг",
    badgeClass: "badge-ok",
  },
  sell_raw: {
    icon: "📦",
    label: "Лучше продать как Raw",
    badgeClass: "badge-warn",
  },
  insufficient_price_data: {
    icon: "ℹ️",
    label: "Недостаточно ценовых данных",
    badgeClass: "badge-muted",
  },
});

const SUBGRADE_LABELS = Object.freeze([
  ["centering", "Центровка"],
  ["corners", "Углы"],
  ["edges", "Края"],
  ["surface", "Поверхность"],
]);

/**
 * Вычисляет дисперсию 3x3 Лапласиана (резкость) и долю пересвеченных пикселей.
 * Совместимо по смыслу с `backend/app/inference.py:check_image_quality`.
 */
export function analyzeImageData(imageData, thresholds = QUALITY_THRESHOLDS) {
  const { width, height, data } = imageData;
  const totalPixels = width * height;
  if (width < 3 || height < 3 || totalPixels === 0) {
    return {
      isAcceptable: false,
      blurScore: 0,
      glareRatio: 0,
      warnings: ["Слишком маленькое изображение для оценки качества."],
    };
  }

  const gray = new Float32Array(totalPixels);
  let glareCount = 0;

  for (let i = 0, p = 0; i < totalPixels; i += 1, p += 4) {
    const lum = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    gray[i] = lum;
    if (lum >= thresholds.glarePixelThreshold) {
      glareCount += 1;
    }
  }

  let lapSum = 0;
  let lapSumSq = 0;
  let interiorCount = 0;

  for (let y = 1; y < height - 1; y += 1) {
    const rowOffset = y * width;
    for (let x = 1; x < width - 1; x += 1) {
      const idx = rowOffset + x;
      const lap =
        gray[idx - width] +
        gray[idx + width] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      lapSum += lap;
      lapSumSq += lap * lap;
      interiorCount += 1;
    }
  }

  const mean = interiorCount > 0 ? lapSum / interiorCount : 0;
  const blurScore =
    interiorCount > 0 ? Math.max(0, lapSumSq / interiorCount - mean * mean) : 0;
  const glareRatio = glareCount / totalPixels;

  const warnings = [];
  if (blurScore < thresholds.minBlurScore) {
    warnings.push(
      `Низкая резкость (${blurScore.toFixed(1)} < ${thresholds.minBlurScore.toFixed(0)}) — переснимите с фокусом на карте.`
    );
  }
  if (glareRatio > thresholds.maxGlareRatio) {
    warnings.push(
      `Сильные блики (${(glareRatio * 100).toFixed(1)}% > ${(thresholds.maxGlareRatio * 100).toFixed(0)}%) — уберите прямую вспышку.`
    );
  }

  return {
    isAcceptable: warnings.length === 0,
    blurScore: Number(blurScore.toFixed(2)),
    glareRatio: Number(glareRatio.toFixed(4)),
    warnings,
  };
}

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) {
    node.className = options.className;
  }
  if (options.text !== undefined) {
    node.textContent = String(options.text);
  }
  if (options.attrs) {
    for (const [k, v] of Object.entries(options.attrs)) {
      if (v !== undefined && v !== null) {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined) {
      node.append(child);
    }
  }
  return node;
}

function formatUsd(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return `$${Number(value).toFixed(2)}`;
}

function formatSignedUsd(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  const num = Number(value);
  const sign = num > 0 ? "+" : num < 0 ? "-" : "";
  return `${sign}$${Math.abs(num).toFixed(2)}`;
}

function formatPct(ratio) {
  return `${(Number(ratio) * 100).toFixed(1)}%`;
}

function extractApiErrorMessage(status, payload) {
  const prefixByStatus = {
    400: "Некорректный файл изображения (400)",
    413: "Размер файла превышает лимит сервера (413)",
    422: "Ошибка валидации параметров или изображения (422)",
    500: "Внутренняя ошибка сервера при оценке (500)",
  };
  const prefix = prefixByStatus[status] || `Ошибка сервера (${status})`;

  if (payload && typeof payload === "object") {
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      return `${prefix}: ${payload.detail}`;
    }
    if (Array.isArray(payload.detail) && payload.detail.length > 0) {
      const msgs = payload.detail
        .map((item) => (item && typeof item.msg === "string" ? item.msg : JSON.stringify(item)))
        .join("; ");
      return `${prefix}: ${msgs}`;
    }
  }
  return prefix;
}

function computeAnalysisDimensions(srcWidth, srcHeight, maxDim = QUALITY_THRESHOLDS.analysisMaxDim) {
  const scale = Math.min(1, maxDim / Math.max(srcWidth, srcHeight, 1));
  return {
    width: Math.max(3, Math.round(srcWidth * scale)),
    height: Math.max(3, Math.round(srcHeight * scale)),
  };
}

function initApp() {
  const state = {
    sides: {
      front: { file: null, url: null, quality: null },
      back: { file: null, url: null, quality: null },
    },
    camera: {
      stream: null,
      targetSide: "front",
      liveTimer: null,
    },
    isSubmitting: false,
  };

  const healthPill = document.getElementById("health-status-pill");
  const healthIcon = document.getElementById("health-icon");
  const healthText = document.getElementById("health-text");
  const healthMeta = document.getElementById("health-meta");
  const healthRefreshBtn = document.getElementById("health-refresh-btn");

  const cameraPanel = document.getElementById("camera-panel");
  const cameraVideo = document.getElementById("camera-video");
  const cameraError = document.getElementById("camera-error");
  const liveQualityBadge = document.getElementById("live-quality-badge");
  const camTargetFrontBtn = document.getElementById("cam-target-front");
  const camTargetBackBtn = document.getElementById("cam-target-back");
  const captureShotBtn = document.getElementById("capture-shot-btn");
  const cameraStopBtn = document.getElementById("camera-stop-btn");

  const gradeForm = document.getElementById("grade-form");
  const gradingFeeInput = document.getElementById("grading-fee");
  const isSlabbedInput = document.getElementById("is-slabbed");
  const precheckWarning = document.getElementById("precheck-warning");
  const formError = document.getElementById("form-error");
  const submitBtn = document.getElementById("submit-grade-btn");
  const submitProgress = document.getElementById("submit-progress");

  const reportSection = document.getElementById("report-section");
  const reportHeading = document.getElementById("report-heading");
  const reportMeta = document.getElementById("report-meta");
  const identifiedCardBox = document.getElementById("identified-card-box");
  const predictedGradeBox = document.getElementById("predicted-grade-box");
  const gradeProbabilitiesBox = document.getElementById("grade-probabilities-box");
  const subgradesBox = document.getElementById("subgrades-box");
  const centeringBox = document.getElementById("centering-box");
  const roiBox = document.getElementById("roi-box");
  const serverQualityBox = document.getElementById("server-quality-box");
  const defectsBox = document.getElementById("defects-box");
  const reportDisclaimer = document.getElementById("report-disclaimer");
  const footerSchemaVersion = document.getElementById("footer-schema-version");

  const analysisCanvas = document.createElement("canvas");
  const analysisCtx = analysisCanvas.getContext("2d", { willReadFrequently: true });

  function evaluateDrawableQuality(source, srcWidth, srcHeight) {
    if (!analysisCtx || srcWidth < 3 || srcHeight < 3) {
      return analyzeImageData({ width: 0, height: 0, data: new Uint8ClampedArray(0) });
    }
    const dims = computeAnalysisDimensions(srcWidth, srcHeight);
    analysisCanvas.width = dims.width;
    analysisCanvas.height = dims.height;
    analysisCtx.drawImage(source, 0, 0, dims.width, dims.height);
    const imgData = analysisCtx.getImageData(0, 0, dims.width, dims.height);
    return analyzeImageData(imgData);
  }

  async function refreshHealth() {
    healthPill.className = "status-pill status-pending";
    healthIcon.textContent = "●";
    healthText.textContent = "Проверка сервера…";
    healthMeta.textContent = "";

    try {
      const resp = await fetch("/health", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data = await resp.json();
      const isOk = data.status === "ok";
      healthPill.className = `status-pill ${isOk ? "status-ok" : "status-warn"}`;
      healthIcon.textContent = isOk ? "✓" : "!";
      healthText.textContent = isOk ? "API готов" : "API деградирован (без БД)";
      const dbText = data.db_connected ? "БД: подключена" : "БД: офлайн";
      healthMeta.textContent = `Веса: ${data.model_bundle_version} • ${dbText}`;
      if (data.schema_version && footerSchemaVersion) {
        footerSchemaVersion.textContent = `v${data.schema_version}`;
      }
    } catch (_err) {
      healthPill.className = "status-pill status-err";
      healthIcon.textContent = "✕";
      healthText.textContent = "Сервер недоступен";
      healthMeta.textContent = "Проверьте запуск uvicorn backend.app.main:app";
    }
  }

  function updatePrecheckBanner() {
    const warnings = [];
    for (const [side, label] of [
      ["front", "Лицо"],
      ["back", "Оборот"],
    ]) {
      const q = state.sides[side].quality;
      if (q && !q.isAcceptable) {
        warnings.push(`${label}: ${q.warnings.join(" ")}`);
      }
    }

    if (warnings.length === 0) {
      precheckWarning.hidden = true;
      precheckWarning.textContent = "";
      submitBtn.textContent = "Оценить карту";
      return;
    }

    precheckWarning.hidden = false;
    precheckWarning.replaceChildren(
      el("strong", { text: "⚠️ Предупреждение пре-чека качества: " }),
      el("span", {
        text: `${warnings.join(" | ")} Вы можете переснять фото или отправить текущие принудительно.`,
      })
    );
    submitBtn.textContent = "Отправить на оценку принудительно";
  }

  function renderSideUI(side) {
    const sideState = state.sides[side];
    const badge = document.getElementById(`${side}-status-badge`);
    const previewImg = document.getElementById(`${side}-preview-img`);
    const placeholder = document.getElementById(`${side}-placeholder`);
    const qualityBox = document.getElementById(`${side}-quality-box`);
    const clearBtn = document.getElementById(`${side}-clear-btn`);

    if (!sideState.file || !sideState.url) {
      badge.className = "badge badge-muted";
      badge.textContent = "Не выбрано";
      previewImg.hidden = true;
      previewImg.removeAttribute("src");
      placeholder.hidden = false;
      clearBtn.hidden = true;
      qualityBox.className = "quality-box";
      qualityBox.replaceChildren(
        el("span", {
          className: "quality-empty",
          text: "Пре-чек резкости и бликов выполнится автоматически после выбора фото.",
        })
      );
      updatePrecheckBanner();
      return;
    }

    previewImg.src = sideState.url;
    previewImg.hidden = false;
    placeholder.hidden = true;
    clearBtn.hidden = false;

    const q = sideState.quality;
    if (!q) {
      badge.className = "badge badge-muted";
      badge.textContent = "Проверка…";
      qualityBox.className = "quality-box";
      qualityBox.replaceChildren(el("span", { text: "Выполняется клиентский пре-чек…" }));
      updatePrecheckBanner();
      return;
    }

    badge.className = `badge ${q.isAcceptable ? "badge-ok" : "badge-warn"}`;
    badge.textContent = q.isAcceptable ? "✓ Готово" : "⚠️ Есть замечания";

    qualityBox.className = `quality-box ${q.isAcceptable ? "is-ok" : "is-warn"}`;
    const metricsRow = el("div", { className: "quality-metrics" }, [
      el("span", { text: `Резкость (Лапласиан): ${q.blurScore.toFixed(1)}` }),
      el("span", { text: `Блики: ${(q.glareRatio * 100).toFixed(1)}%` }),
    ]);
    const statusLine = q.isAcceptable
      ? el("div", { text: "✓ Резкость и освещение в норме для анализа." })
      : el("div", { className: "quality-note", text: `⚠️ ${q.warnings.join(" ")}` });

    qualityBox.replaceChildren(metricsRow, statusLine);
    updatePrecheckBanner();
  }

  function clearSide(side) {
    const prevUrl = state.sides[side].url;
    if (prevUrl) {
      URL.revokeObjectURL(prevUrl);
    }
    state.sides[side] = { file: null, url: null, quality: null };
    const input = document.getElementById(`${side}-file-input`);
    if (input) {
      input.value = "";
    }
    renderSideUI(side);
  }

  async function setSideFile(side, file) {
    formError.hidden = true;
    if (!file) {
      return;
    }
    if (file.type && !file.type.startsWith("image/")) {
      formError.hidden = false;
      formError.textContent = `Файл "${file.name}" не похож на изображение. Выберите JPEG, PNG или WebP.`;
      return;
    }

    const nextUrl = URL.createObjectURL(file);
    const prevUrl = state.sides[side].url;
    if (prevUrl) {
      URL.revokeObjectURL(prevUrl);
    }

    state.sides[side] = { file, url: nextUrl, quality: null };
    renderSideUI(side);

    try {
      const img = await new Promise((resolve, reject) => {
        const loader = new Image();
        loader.onload = () => resolve(loader);
        loader.onerror = () => reject(new Error("Не удалось декодировать изображение."));
        loader.src = nextUrl;
      });
      if (state.sides[side].url !== nextUrl) {
        return;
      }
      state.sides[side].quality = evaluateDrawableQuality(img, img.naturalWidth, img.naturalHeight);
      renderSideUI(side);
    } catch (_err) {
      clearSide(side);
      formError.hidden = false;
      formError.textContent = `Не удалось прочитать изображение для стороны "${side === "front" ? "Лицо" : "Оборот"}".`;
    }
  }

  function setCameraTarget(side) {
    state.camera.targetSide = side;
    const isFront = side === "front";
    camTargetFrontBtn.classList.toggle("is-active", isFront);
    camTargetFrontBtn.setAttribute("aria-pressed", String(isFront));
    camTargetBackBtn.classList.toggle("is-active", !isFront);
    camTargetBackBtn.setAttribute("aria-pressed", String(!isFront));
    captureShotBtn.textContent = isFront ? "Снять: Лицо (Front)" : "Снять: Оборот (Back)";
  }

  function stopCamera() {
    if (state.camera.liveTimer !== null) {
      window.clearInterval(state.camera.liveTimer);
      state.camera.liveTimer = null;
    }
    if (state.camera.stream) {
      for (const track of state.camera.stream.getTracks()) {
        track.stop();
      }
      state.camera.stream = null;
    }
    cameraVideo.srcObject = null;
    cameraPanel.hidden = true;
  }

  function updateLiveQualityBadge() {
    if (cameraPanel.hidden || cameraVideo.readyState < 2 || !cameraVideo.videoWidth) {
      return;
    }
    const q = evaluateDrawableQuality(cameraVideo, cameraVideo.videoWidth, cameraVideo.videoHeight);
    if (q.isAcceptable) {
      liveQualityBadge.textContent = `✓ Резкость ${q.blurScore.toFixed(0)} • Блики ${(q.glareRatio * 100).toFixed(1)}%`;
      liveQualityBadge.style.borderColor = "#22c55e";
    } else {
      liveQualityBadge.textContent = `⚠️ Резкость ${q.blurScore.toFixed(0)} • Блики ${(q.glareRatio * 100).toFixed(1)}%`;
      liveQualityBadge.style.borderColor = "#f59e0b";
    }
  }

  async function openCamera(side) {
    setCameraTarget(side);
    cameraError.hidden = true;
    cameraError.textContent = "";

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      cameraError.hidden = false;
      cameraError.textContent =
        "Камера недоступна в этом браузере или контексте (для мобильных устройств требуется HTTPS/localhost). Используйте кнопку «Выбрать файл».";
      return;
    }

    if (state.camera.stream) {
      cameraPanel.hidden = false;
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      });
      state.camera.stream = stream;
      cameraVideo.srcObject = stream;
      cameraPanel.hidden = false;
      await cameraVideo.play();
      updateLiveQualityBadge();
      state.camera.liveTimer = window.setInterval(updateLiveQualityBadge, 550);
    } catch (err) {
      stopCamera();
      cameraError.hidden = false;
      const reason = err && err.name === "NotAllowedError"
        ? "Доступ к камере запрещен пользователем."
        : "Не удалось запустить камеру.";
      cameraError.textContent = `${reason} Вы можете загрузить фото через «Выбрать файл».`;
    }
  }

  function computeCaptureCropRect() {
    const vw = cameraVideo.videoWidth;
    const vh = cameraVideo.videoHeight;
    const stageRect = cameraVideo.getBoundingClientRect();
    const maskEl = cameraPanel.querySelector(".card-frame-mask");
    if (!vw || !vh || !stageRect.width || !stageRect.height || !maskEl) {
      return { sx: 0, sy: 0, sw: vw, sh: vh };
    }

    const maskRect = maskEl.getBoundingClientRect();
    const scale = Math.max(stageRect.width / vw, stageRect.height / vh);
    const renderedW = vw * scale;
    const renderedH = vh * scale;
    const offsetX = (renderedW - stageRect.width) / 2;
    const offsetY = (renderedH - stageRect.height) / 2;

    const rawX = (maskRect.left - stageRect.left + offsetX) / scale;
    const rawY = (maskRect.top - stageRect.top + offsetY) / scale;
    const rawW = maskRect.width / scale;
    const rawH = maskRect.height / scale;

    // Небольшой запас по краям (8%), чтобы модель сегментации видела фон и контур карты
    const padX = rawW * 0.08;
    const padY = rawH * 0.08;
    const sx = Math.max(0, Math.floor(rawX - padX));
    const sy = Math.max(0, Math.floor(rawY - padY));
    const ex = Math.min(vw, Math.ceil(rawX + rawW + padX));
    const ey = Math.min(vh, Math.ceil(rawY + rawH + padY));
    const sw = ex - sx;
    const sh = ey - sy;

    if (sw < 64 || sh < 64) {
      return { sx: 0, sy: 0, sw: vw, sh: vh };
    }
    return { sx, sy, sw, sh };
  }

  async function captureCurrentFrame() {
    if (!cameraVideo.videoWidth || !cameraVideo.videoHeight) {
      return;
    }
    const { sx, sy, sw, sh } = computeCaptureCropRect();
    const shotCanvas = document.createElement("canvas");
    shotCanvas.width = sw;
    shotCanvas.height = sh;
    const shotCtx = shotCanvas.getContext("2d");
    if (!shotCtx) {
      return;
    }
    shotCtx.drawImage(cameraVideo, sx, sy, sw, sh, 0, 0, sw, sh);

    const blob = await new Promise((resolve) =>
      shotCanvas.toBlob(resolve, "image/jpeg", 0.92)
    );
    if (!blob) {
      return;
    }
    const targetSide = state.camera.targetSide;
    const capturedFile = new File([blob], `${targetSide}-capture.jpg`, {
      type: "image/jpeg",
    });
    await setSideFile(targetSide, capturedFile);

    const otherSide = targetSide === "front" ? "back" : "front";
    if (!state.sides[otherSide].file) {
      setCameraTarget(otherSide);
    } else {
      stopCamera();
    }
  }

  function renderIdentifiedCard(card) {
    if (!card) {
      identifiedCardBox.replaceChildren(
        el("h3", { text: "Идентификация карты" }),
        el("div", { className: "card-id-title", text: "Карта не определена" }),
        el("p", {
          className: "field-hint",
          text: "Каталог карт недоступен или совпадение в pgvector не найдено. Оценка состояния и дефектов выполнена в автономном режиме.",
        })
      );
      return;
    }

    identifiedCardBox.replaceChildren(
      el("h3", { text: "Идентифицированная карта" }),
      el("div", { className: "card-id-title", text: card.name }),
      el("dl", { className: "meta-kv-list" }, [
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Сет" }),
          el("dd", { text: card.set_name }),
        ]),
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Номер" }),
          el("dd", { text: card.card_number }),
        ]),
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Уверенность" }),
          el("dd", { text: formatPct(card.match_confidence) }),
        ]),
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "ID каталога" }),
          el("dd", { text: card.external_id }),
        ]),
      ])
    );
  }

  function renderPredictedGrade(result) {
    predictedGradeBox.replaceChildren(
      el("h3", { text: "Прогноз итогового грейда" }),
      el("div", { className: "grade-score-row" }, [
        el("span", { className: "grade-number", text: Number(result.predicted_grade).toFixed(1) }),
        el("span", { className: "grade-scale-tag", text: result.scale }),
      ]),
      el("p", {
        className: "field-hint",
        text: `Набор моделей: ${result.model_bundle_version}`,
      })
    );
  }

  function renderGradeProbabilities(probs) {
    const entries = Object.entries(probs || {}).sort((a, b) => Number(b[0]) - Number(a[0]));
    const maxProb = entries.reduce((acc, [, v]) => Math.max(acc, Number(v)), 0);

    const rows = entries.map(([grade, prob]) => {
      const p = Math.max(0, Math.min(1, Number(prob)));
      const isTop = p > 0 && Math.abs(p - maxProb) < 1e-6;
      const fill = el("div", { className: "bar-fill" });
      fill.style.width = `${(p * 100).toFixed(1)}%`;

      return el("div", { className: `bar-row ${isTop ? "is-top" : ""}` }, [
        el("span", { className: "bar-label", text: `Grade ${grade}` }),
        el("div", { className: "bar-track" }, [fill]),
        el("span", { text: `${(p * 100).toFixed(1)}%` }),
      ]);
    });

    gradeProbabilitiesBox.replaceChildren(
      el("h3", { text: "Распределение вероятностей" }),
      rows.length
        ? el("div", { className: "bar-list" }, rows)
        : el("p", { className: "field-hint", text: "Нет данных о вероятностях." })
    );
  }

  function renderSubgrades(subgrades) {
    const tiles = SUBGRADE_LABELS.map(([key, title]) => {
      const val = Number(subgrades[key]);
      const fill = el("div", { className: "bar-fill" });
      fill.style.width = `${Math.max(0, Math.min(100, (val / 10) * 100)).toFixed(1)}%`;
      return el("div", { className: "subgrade-tile" }, [
        el("div", { className: "subgrade-head" }, [
          el("span", { text: title }),
          el("span", { className: "subgrade-val", text: val.toFixed(1) }),
        ]),
        el("div", { className: "bar-track" }, [fill]),
      ]);
    });

    subgradesBox.replaceChildren(
      el("h3", { text: "Четыре субгрейда" }),
      el("div", { className: "subgrades-grid" }, tiles)
    );
  }

  function renderCenteringAxis(label, aPct, bPct) {
    const barA = el("div", { className: "split-bar-a" });
    barA.style.width = `${Number(aPct).toFixed(1)}%`;
    const barB = el("div", { className: "split-bar-b" });
    barB.style.width = `${Number(bPct).toFixed(1)}%`;

    return el("div", { className: "centering-axis" }, [
      el("span", { text: `${label}: ${Number(aPct).toFixed(1)}% / ${Number(bPct).toFixed(1)}%` }),
      el("div", { className: "split-bar" }, [barA, barB]),
    ]);
  }

  function renderCentering(front, back) {
    const buildBlock = (title, metrics) =>
      el("div", { className: "centering-block" }, [
        el("div", { className: "centering-head" }, [
          el("span", { text: title }),
          el("span", { text: `Балл: ${Number(metrics.score_10).toFixed(1)} / 10` }),
        ]),
        renderCenteringAxis("Лево / Право", metrics.left_pct, metrics.right_pct),
        renderCenteringAxis("Верх / Низ", metrics.top_pct, metrics.bottom_pct),
      ]);

    centeringBox.replaceChildren(
      el("h3", { text: "Геометрическая центровка" }),
      el("div", { className: "centering-sides" }, [
        buildBlock("Лицо (Front)", front),
        buildBlock("Оборот (Back)", back),
      ])
    );
  }

  function renderROI(roi) {
    if (!roi) {
      roiBox.replaceChildren(
        el("h3", { text: "Экономика грейдинга (ROI)" }),
        el("p", { className: "field-hint", text: "Расчет ROI недоступен для данного запроса." })
      );
      return;
    }

    const recMeta = ROI_RECOMMENDATIONS[roi.recommendation] || {
      icon: "ℹ️",
      label: roi.recommendation,
      badgeClass: "badge-muted",
    };

    roiBox.replaceChildren(
      el("h3", { text: "Экономика грейдинга (GradingROI)" }),
      el("div", {}, [
        el("span", {
          className: `badge ${recMeta.badgeClass}`,
          text: `${recMeta.icon} ${recMeta.label}`,
        }),
      ]),
      el("dl", { className: "meta-kv-list" }, [
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Цена Raw" }),
          el("dd", { text: formatUsd(roi.raw_price_usd) }),
        ]),
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Цена PSA 9" }),
          el("dd", { text: formatUsd(roi.psa9_price_usd) }),
        ]),
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Цена PSA 10" }),
          el("dd", { text: formatUsd(roi.psa10_price_usd) }),
        ]),
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Стоимость грейдинга" }),
          el("dd", { text: formatUsd(roi.grading_fee_usd) }),
        ]),
        el("div", { className: "meta-kv-item" }, [
          el("dt", { text: "Ожидаемый прирост (EV)" }),
          el("dd", { text: formatSignedUsd(roi.expected_value_usd) }),
        ]),
      ])
    );
  }

  function renderServerQualityChecks(checks) {
    const items = (checks || []).map((qc) => {
      const sideTitle = qc.side === "front" ? "Лицо (Front)" : "Оборот (Back)";
      const badge = el("span", {
        className: `badge ${qc.is_acceptable ? "badge-ok" : "badge-warn"}`,
        text: qc.is_acceptable ? "✓ Принято сервером" : "⚠️ Замечание сервера",
      });

      const children = [
        el("div", { className: "defect-item-head" }, [
          el("strong", { text: sideTitle }),
          badge,
        ]),
        el("div", {
          text: `Лапласиан: ${Number(qc.blur_score).toFixed(2)} • Пересветы: ${(Number(qc.glare_ratio) * 100).toFixed(2)}%`,
        }),
      ];
      if (qc.rejection_reason) {
        children.push(el("div", { className: "quality-note", text: qc.rejection_reason }));
      }
      return el("div", { className: "qc-item" }, children);
    });

    serverQualityBox.replaceChildren(
      el("h3", { text: "Серверная проверка качества (ImageQualityCheck)" }),
      el("div", { className: "quality-check-list" }, items)
    );
  }

  function renderDefects(defects) {
    const listItems = [];
    const boxElementsByIndex = new Map();

    const highlightDefect = (index, active) => {
      const box = boxElementsByIndex.get(index);
      const item = listItems[index];
      if (box) {
        box.classList.toggle("is-highlighted", active);
      }
      if (item) {
        item.classList.toggle("is-highlighted", active);
      }
    };

    const buildStage = (side, title) => {
      const stage = el("div", { className: "defect-stage" });
      if (state.sides[side].url) {
        stage.append(
          el("img", {
            attrs: {
              src: state.sides[side].url,
              alt: `Карта дефектов: ${title}`,
            },
          })
        );
      }

      defects.forEach((defect, idx) => {
        if (defect.side !== side) {
          return;
        }
        const { x1, y1, x2, y2 } = defect.bbox;
        const label = DEFECT_LABELS[defect.defect_type] || defect.defect_type;
        const box = el(
          "button",
          {
            className: `defect-bbox ${Number(defect.severity) >= 0.6 ? "is-severe" : ""}`,
            attrs: {
              type: "button",
              "aria-label": `${title}: ${label}, уверенность ${formatPct(defect.confidence)}`,
            },
          },
          [el("span", { className: "defect-bbox-tag", text: label })]
        );
        box.style.left = `${(x1 * 100).toFixed(2)}%`;
        box.style.top = `${(y1 * 100).toFixed(2)}%`;
        box.style.width = `${Math.max(1, (x2 - x1) * 100).toFixed(2)}%`;
        box.style.height = `${Math.max(1, (y2 - y1) * 100).toFixed(2)}%`;

        box.addEventListener("mouseenter", () => highlightDefect(idx, true));
        box.addEventListener("mouseleave", () => highlightDefect(idx, false));
        box.addEventListener("focus", () => highlightDefect(idx, true));
        box.addEventListener("blur", () => highlightDefect(idx, false));
        boxElementsByIndex.set(idx, box);
        stage.append(box);
      });

      return el("div", { className: "defect-map-panel" }, [
        el("div", { className: "defect-map-title", text: title }),
        stage,
      ]);
    };

    defects.forEach((defect, idx) => {
      const label = DEFECT_LABELS[defect.defect_type] || defect.defect_type;
      const sideLabel = defect.side === "front" ? "Лицо" : "Оборот";
      const { x1, y1, x2, y2 } = defect.bbox;
      const item = el("li", { className: "defect-item" }, [
        el("div", { className: "defect-item-head" }, [
          el("span", { text: `${sideLabel}: ${label}` }),
          el("span", {
            className: `badge ${Number(defect.severity) >= 0.6 ? "badge-err" : "badge-warn"}`,
            text: `Серьезность ${(Number(defect.severity) * 100).toFixed(0)}%`,
          }),
        ]),
        el("div", {
          className: "field-hint",
          text: `Уверенность: ${formatPct(defect.confidence)} • BBox: [${x1.toFixed(2)}, ${y1.toFixed(2)}, ${x2.toFixed(2)}, ${y2.toFixed(2)}]`,
        }),
      ]);
      item.addEventListener("mouseenter", () => highlightDefect(idx, true));
      item.addEventListener("mouseleave", () => highlightDefect(idx, false));
      listItems.push(item);
    });

    const listContainer =
      listItems.length > 0
        ? el("ul", { className: "defects-list" }, listItems)
        : el("p", {
            className: "field-hint",
            text: "Дефекты не обнаружены (или активен базовый фоллбек-детектор без обученных весов defects.onnx).",
          });

    defectsBox.replaceChildren(
      el("h3", { text: `Карта дефектов (${defects.length})` }),
      el("p", {
        className: "field-hint",
        text: "Проекция нормализованных рамок NormalizedBBox [0.0, 1.0] относительно канонического скана 1500×2100 px.",
      }),
      el("div", { className: "defects-layout" }, [
        el("div", { className: "defects-maps" }, [
          buildStage("front", "Лицо (Front)"),
          buildStage("back", "Оборот (Back)"),
        ]),
        listContainer,
      ])
    );
  }

  function renderGradingResult(result) {
    reportMeta.textContent = `Схема ${result.schema_version} • Шкала ${result.scale} • Пакет весов ${result.model_bundle_version}`;
    renderIdentifiedCard(result.identified_card);
    renderPredictedGrade(result);
    renderGradeProbabilities(result.grade_probabilities);
    renderSubgrades(result.subgrades);
    renderCentering(result.centering_front, result.centering_back);
    renderROI(result.roi);
    renderServerQualityChecks(result.quality_checks);
    renderDefects(result.defects || []);
    reportDisclaimer.textContent = result.disclaimer;

    reportSection.hidden = false;
    reportSection.scrollIntoView({ behavior: "smooth", block: "start" });
    reportHeading.focus({ preventScroll: true });
  }

  // Event bindings
  healthRefreshBtn.addEventListener("click", refreshHealth);

  camTargetFrontBtn.addEventListener("click", () => setCameraTarget("front"));
  camTargetBackBtn.addEventListener("click", () => setCameraTarget("back"));
  captureShotBtn.addEventListener("click", captureCurrentFrame);
  cameraStopBtn.addEventListener("click", stopCamera);

  for (const btn of document.querySelectorAll("[data-open-camera]")) {
    btn.addEventListener("click", () => openCamera(btn.dataset.openCamera));
  }

  for (const btn of document.querySelectorAll("[data-clear-side]")) {
    btn.addEventListener("click", () => clearSide(btn.dataset.clearSide));
  }

  for (const side of ["front", "back"]) {
    const fileInput = document.getElementById(`${side}-file-input`);
    const dropzone = document.getElementById(`${side}-dropzone`);

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) {
        setSideFile(side, file);
      }
    });

    dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });

    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("is-dragover");
    });

    dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragover");
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) {
        setSideFile(side, file);
      }
    });
  }

  gradingFeeInput.addEventListener("input", () => {
    gradingFeeInput.setCustomValidity("");
    gradingFeeInput.removeAttribute("aria-invalid");
    formError.hidden = true;
  });

  gradeForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.isSubmitting) {
      return;
    }

    formError.hidden = true;
    formError.textContent = "";

    if (!state.sides.front.file || !state.sides.back.file) {
      const missing = !state.sides.front.file ? "лицевую сторону (Front)" : "оборотную сторону (Back)";
      formError.hidden = false;
      formError.textContent = `Загрузите или снимите ${missing} перед отправкой.`;
      const focusTarget = document.getElementById(
        !state.sides.front.file ? "front-dropzone" : "back-dropzone"
      );
      focusTarget.focus();
      return;
    }

    const feeRaw = gradingFeeInput.value.trim();
    const feeValue = Number(feeRaw);
    if (feeRaw === "" || Number.isNaN(feeValue) || feeValue < 0) {
      gradingFeeInput.setCustomValidity("Укажите неотрицательное число в USD.");
      gradingFeeInput.setAttribute("aria-invalid", "true");
      formError.hidden = false;
      formError.textContent = "Стоимость грейдинга должна быть числом >= 0.";
      gradingFeeInput.focus();
      return;
    }

    const selectedScaleInput = gradeForm.querySelector('input[name="scale"]:checked');
    const scaleValue = selectedScaleInput ? selectedScaleInput.value : "PSA";

    const formData = new FormData();
    formData.append("front", state.sides.front.file);
    formData.append("back", state.sides.back.file);
    formData.append("scale", scaleValue);
    formData.append("is_slabbed", isSlabbedInput.checked ? "true" : "false");
    formData.append("grading_fee_usd", String(feeValue));

    state.isSubmitting = true;
    submitBtn.disabled = true;
    submitProgress.hidden = false;

    try {
      const resp = await fetch("/api/v1/grade", {
        method: "POST",
        body: formData,
      });

      let payload = null;
      try {
        payload = await resp.json();
      } catch (_jsonErr) {
        payload = null;
      }

      if (!resp.ok) {
        formError.hidden = false;
        formError.textContent = extractApiErrorMessage(resp.status, payload);
        return;
      }

      renderGradingResult(payload);
    } catch (_networkErr) {
      formError.hidden = false;
      formError.textContent =
        "Сетевой сбой при обращении к /api/v1/grade. Проверьте, что сервер запущен и доступен.";
    } finally {
      state.isSubmitting = false;
      submitBtn.disabled = false;
      submitProgress.hidden = true;
    }
  });

  window.addEventListener("beforeunload", stopCamera);
  refreshHealth();
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
}
