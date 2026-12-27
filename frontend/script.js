(() => {
  "use strict";

  const MAX_BYTES = 8 * 1024 * 1024;
  const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];

  const $ = (id) => document.getElementById(id);
  const dom = {
    headerStatus: $("headerStatus"),
    headerStatusText: $("headerStatusText"),
    factClasses: $("factClasses"),
    factImages: $("factImages"),
    factExperiments: $("factExperiments"),
    modelBadge: $("modelBadge"),
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    dropEmpty: $("dropEmpty"),
    previewWrap: $("previewWrap"),
    previewImage: $("previewImage"),
    previewName: $("previewName"),
    previewSize: $("previewSize"),
    changeImageBtn: $("changeImageBtn"),
    uploadError: $("uploadError"),
    predictBtn: $("predictBtn"),
    actionHint: $("actionHint"),
    cameraBtn: $("cameraBtn"),
    cameraPanel: $("cameraPanel"),
    cameraVideo: $("cameraVideo"),
    captureBtn: $("captureBtn"),
    closeCameraBtn: $("closeCameraBtn"),
    cameraError: $("cameraError"),
    sampleStrip: $("sampleStrip"),
    resultEmpty: $("resultEmpty"),
    resultLoading: $("resultLoading"),
    resultError: $("resultError"),
    resultErrorText: $("resultErrorText"),
    retryBtn: $("retryBtn"),
    resultSuccess: $("resultSuccess"),
    predictionZh: $("predictionZh"),
    predictionEn: $("predictionEn"),
    predictionDesc: $("predictionDesc"),
    confidenceRing: $("confidenceRing"),
    confidenceValue: $("confidenceValue"),
    warningBox: $("warningBox"),
    warningText: $("warningText"),
    top3List: $("top3List"),
    latencyValue: $("latencyValue"),
    modelVersionValue: $("modelVersionValue"),
    inputSizeValue: $("inputSizeValue"),
    careText: $("careText"),
    tryAgainBtn: $("tryAgainBtn"),
    resetBtn: $("resetBtn"),
    infoArch: $("infoArch"),
    infoParams: $("infoParams"),
    infoInput: $("infoInput"),
    classChips: $("classChips"),
    infoDatasetCount: $("infoDatasetCount"),
    infoLicense: $("infoLicense"),
    toast: $("toast"),
    year: $("year"),
  };

  let modelInfo = null;
  let currentFile = null;
  let previewUrl = null;
  let isPredicting = false;
  let serviceReady = false;
  let cameraStream = null;
  let toastTimer = null;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
  }

  function formatParameters(value) {
    if (!Number.isFinite(value)) return "—";
    if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)} M`;
    if (value >= 1_000) return `${(value / 1_000).toFixed(1)} K`;
    return String(value);
  }

  async function fetchJSON(url, options = {}, timeoutMs = 30000) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal });
      const text = await response.text();
      let payload = null;
      try {
        payload = text ? JSON.parse(text) : null;
      } catch (_error) {
        payload = null;
      }
      if (!response.ok) {
        const message = (payload && (payload.error || payload.message)) || `请求失败（HTTP ${response.status}）`;
        throw new Error(message);
      }
      if (payload === null) {
        throw new Error("服务返回了无法解析的数据。");
      }
      return payload;
    } finally {
      window.clearTimeout(timer);
    }
  }

  function showToast(message) {
    if (!dom.toast) return;
    dom.toast.textContent = message;
    dom.toast.hidden = false;
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      dom.toast.hidden = true;
    }, 4500);
  }

  function setServiceStatus(kind, text) {
    dom.headerStatus.classList.remove("service-pill--ready", "service-pill--error", "service-pill--pending");
    dom.headerStatus.classList.add(`service-pill--${kind}`);
    dom.headerStatusText.textContent = text;
  }

  function setUploadError(message) {
    if (!message) {
      dom.uploadError.hidden = true;
      dom.uploadError.textContent = "";
      return;
    }
    dom.uploadError.textContent = message;
    dom.uploadError.hidden = false;
  }

  function showResultState(state, message = "") {
    dom.resultEmpty.hidden = state !== "empty";
    dom.resultLoading.hidden = state !== "loading";
    dom.resultError.hidden = state !== "error";
    dom.resultSuccess.hidden = state !== "success";
    if (state === "error") {
      dom.resultErrorText.textContent = message || "请稍后重试。";
    }
  }

  function updatePredictButton() {
    dom.predictBtn.disabled = !currentFile || !serviceReady || isPredicting;
    const label = dom.predictBtn.querySelector(".button-label");
    if (label) {
      label.textContent = isPredicting ? "正在识别…" : "开始识别";
    }
    if (!isPredicting) {
      if (!serviceReady) {
        dom.actionHint.textContent = "模型服务尚未就绪，请检查后端是否已启动";
      } else if (!currentFile) {
        dom.actionHint.textContent = "先选择一张图片，模型会实时推理";
      } else {
        dom.actionHint.textContent = "图片已就绪，点击开始识别";
      }
    }
  }

  function validateFile(file) {
    if (!file) return "没有选择文件，请重新选择。";
    const name = (file.name || "").toLowerCase();
    const extension = ALLOWED_EXTENSIONS.find((item) => name.endsWith(item));
    const typeAllowed = ["image/jpeg", "image/png", "image/webp"].includes(file.type);
    if (!typeAllowed && !extension) {
      return "不支持的文件类型，请选择 JPG、PNG 或 WEBP 图片。";
    }
    if (!extension) {
      return "文件扩展名不受支持，请使用 .jpg、.jpeg、.png 或 .webp 图片。";
    }
    if (file.size === 0) {
      return "文件为空，请重新选择一张有效图片。";
    }
    if (file.size > MAX_BYTES) {
      return `图片大小为 ${formatBytes(file.size)}，超过 8 MB 限制，请压缩后重试。`;
    }
    return null;
  }

  function revokePreviewUrl() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
  }

  function selectFile(file) {
    const error = validateFile(file);
    if (error) {
      setUploadError(error);
      return false;
    }
    setUploadError("");
    stopCamera();
    revokePreviewUrl();
    currentFile = file;
    previewUrl = URL.createObjectURL(file);
    dom.previewImage.src = previewUrl;
    dom.previewImage.alt = `待识别图片：${file.name}`;
    dom.previewName.textContent = file.name;
    dom.previewSize.textContent = `${formatBytes(file.size)} · ${file.type || "image"}`;
    dom.dropEmpty.hidden = true;
    dom.previewWrap.hidden = false;
    showResultState("empty");
    updatePredictButton();
    return true;
  }

  function resetUpload() {
    stopCamera();
    revokePreviewUrl();
    currentFile = null;
    dom.fileInput.value = "";
    dom.previewImage.removeAttribute("src");
    dom.previewWrap.hidden = true;
    dom.dropEmpty.hidden = false;
    setUploadError("");
    showResultState("empty");
    updatePredictButton();
  }

  function renderTop3(items) {
    dom.top3List.replaceChildren();
    items.forEach((item, index) => {
      const row = document.createElement("div");
      row.className = "top3-row";

      const name = document.createElement("span");
      name.className = "top3-name";
      const strong = document.createElement("strong");
      strong.textContent = item.label_zh || item.class;
      name.append(strong, ` ${item.class}`);
      if (index === 0) {
        strong.style.color = "#284c35";
      }

      const track = document.createElement("span");
      track.className = "top3-track";
      const fill = document.createElement("span");
      fill.className = "top3-fill";
      fill.style.width = `${Math.max(2, Math.round(item.score * 100))}%`;
      track.append(fill);

      const score = document.createElement("span");
      score.className = "top3-score";
      score.textContent = `${(item.score * 100).toFixed(1)}%`;

      row.append(name, track, score);
      dom.top3List.append(row);
    });
  }

  function renderPrediction(result) {
    dom.predictionZh.textContent = result.label_zh || result.prediction;
    dom.predictionEn.textContent = result.prediction;
    dom.predictionDesc.textContent = result.description || "";
    dom.confidenceValue.textContent = `${(result.confidence * 100).toFixed(1)}%`;
    dom.confidenceRing.style.setProperty("--score", (result.confidence * 100).toFixed(1));
    renderTop3(result.top3 || []);

    dom.latencyValue.textContent = Number.isFinite(result.latency_ms)
      ? `${result.latency_ms.toFixed(1)} ms`
      : "—";
    dom.modelVersionValue.textContent = result.model_version || (modelInfo && modelInfo.model_version) || "—";
    dom.inputSizeValue.textContent = modelInfo ? `${modelInfo.image_size} × ${modelInfo.image_size}` : "—";
    dom.careText.textContent = result.care ? `养护提示：${result.care}` : "";

    if (result.warning) {
      dom.warningText.textContent = result.warning;
      dom.warningBox.hidden = false;
    } else {
      dom.warningBox.hidden = true;
    }
    dom.modelBadge.textContent = `${result.model_name || "FlowerResNet18"} · v${result.model_version || "1.0.0"}`;
    showResultState("success");
  }

  async function predictCurrent() {
    if (isPredicting || !currentFile) return;
    if (!serviceReady) {
      showToast("模型服务尚未就绪，请确认 Flask 服务已启动。");
      return;
    }
    isPredicting = true;
    updatePredictButton();
    showResultState("loading");
    dom.actionHint.textContent = "正在调用 PyTorch 模型，请稍候…";

    const formData = new FormData();
    formData.append("file", currentFile, currentFile.name);
    let outcome = "";
    try {
      const result = await fetchJSON("/predict", { method: "POST", body: formData }, 45000);
      renderPrediction(result);
      outcome = "success";
    } catch (error) {
      const message = error.name === "AbortError"
        ? "请求超时，请确认后端服务正常运行后重试。"
        : (error.message || "识别请求失败，请稍后重试。");
      showResultState("error", message);
      outcome = "error";
    } finally {
      isPredicting = false;
      updatePredictButton();
    }
    if (outcome === "success") {
      dom.actionHint.textContent = "识别完成，可再次预测或更换图片";
    } else if (outcome === "error") {
      dom.actionHint.textContent = "识别失败，可重试或更换图片";
    }
  }

  async function loadSample(sample) {
    if (isPredicting) return;
    setUploadError("");
    dom.actionHint.textContent = "正在加载测试集样例…";
    try {
      const response = await fetch(`/static/samples/${sample.name}.jpg`, { cache: "no-store" });
      if (!response.ok) throw new Error("样例图片加载失败。");
      const blob = await response.blob();
      const file = new File([blob], `${sample.name}.jpg`, { type: blob.type || "image/jpeg" });
      if (selectFile(file)) {
        await predictCurrent();
      }
    } catch (error) {
      setUploadError(error.message || "样例图片加载失败，请改用本地上传。");
      dom.actionHint.textContent = "样例加载失败";
    }
  }

  function buildSamples(classes) {
    dom.sampleStrip.replaceChildren();
    classes.forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample-item";
      button.title = `使用 ${item.label_zh} 测试集样例`;
      button.setAttribute("aria-label", `使用${item.label_zh}样例`);
      const image = document.createElement("img");
      image.src = `/static/samples/${item.name}.jpg`;
      image.alt = `${item.label_zh}样例`;
      image.loading = "lazy";
      const label = document.createElement("span");
      label.textContent = item.label_zh;
      button.append(image, label);
      button.addEventListener("click", () => loadSample(item));
      dom.sampleStrip.append(button);
    });
  }

  function applyModelInfo(info) {
    modelInfo = info;
    dom.modelBadge.textContent = `${info.model_name} · v${info.model_version}`;
    dom.factClasses.textContent = String(info.num_classes);
    dom.factExperiments.textContent = "3";
    dom.infoArch.textContent = info.arch === "resnet18" ? "ResNet18" : info.arch;
    dom.infoParams.textContent = formatParameters(info.total_parameters);
    dom.infoInput.textContent = `${info.image_size} × ${info.image_size}`;
    dom.inputSizeValue.textContent = `${info.image_size} × ${info.image_size}`;
    dom.modelVersionValue.textContent = info.model_version || "—";
    dom.classChips.replaceChildren();
    buildSamples(info.classes);
    info.classes.forEach((item) => {
      const chip = document.createElement("span");
      chip.className = "class-chip";
      const name = document.createElement("span");
      name.textContent = item.label_zh;
      const latin = document.createElement("small");
      latin.textContent = item.name;
      chip.append(name, latin);
      dom.classChips.append(chip);
    });
  }

  async function loadModelInfo() {
    try {
      const info = await fetchJSON("/model-info", { cache: "no-store" });
      applyModelInfo(info);
      return info;
    } catch (error) {
      dom.modelBadge.textContent = "模型信息不可用";
      dom.sampleStrip.replaceChildren();
      showToast("无法获取模型信息，请检查 Flask 服务。");
      throw error;
    }
  }

  async function loadDatasetInfo() {
    try {
      const info = await fetchJSON("/dataset-info", { cache: "no-store" });
      dom.factImages.textContent = Number(info.selected_total).toLocaleString("zh-CN");
      dom.infoDatasetCount.textContent = `${Number(info.selected_total).toLocaleString("zh-CN")} 张 / 五类`;
      dom.infoLicense.textContent = info.license || "CC-BY 2.0";
    } catch (error) {
      dom.infoDatasetCount.textContent = "见 dataset/";
    }
  }

  async function loadHealth() {
    try {
      const health = await fetchJSON("/health", { cache: "no-store" }, 10000);
      serviceReady = Boolean(health.model_loaded);
      if (serviceReady) {
        setServiceStatus("ready", `${health.model_name || "模型"} 服务已就绪`);
      } else {
        setServiceStatus("error", "模型未加载");
      }
    } catch (error) {
      serviceReady = false;
      setServiceStatus("error", "模型服务不可用");
      showToast("无法连接后端服务，请先运行 python src/app.py。");
    }
    updatePredictButton();
  }

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    if (dom.cameraVideo) {
      dom.cameraVideo.srcObject = null;
    }
    if (dom.cameraPanel) {
      dom.cameraPanel.hidden = true;
    }
    if (dom.cameraBtn) {
      dom.cameraBtn.textContent = "使用摄像头拍摄";
    }
    if (dom.cameraError) {
      dom.cameraError.hidden = true;
    }
  }

  function cameraErrorMessage(error) {
    if (error.name === "NotAllowedError" || error.name === "SecurityError") {
      return "没有获得摄像头权限，请在浏览器地址栏允许访问后重试。";
    }
    if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
      return "未检测到可用摄像头，请改用本地上传。";
    }
    if (error.name === "NotReadableError" || error.name === "TrackStartError") {
      return "摄像头正被其他程序占用，请关闭占用后重试。";
    }
    return "无法打开摄像头，请检查设备或改用本地上传。";
  }

  async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      dom.cameraError.textContent = "当前浏览器或页面环境不支持摄像头采集，请使用本地上传。";
      dom.cameraError.hidden = false;
      return;
    }
    try {
      stopCamera();
      cameraStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 960 } },
      });
      dom.cameraVideo.srcObject = cameraStream;
      await dom.cameraVideo.play();
      dom.cameraPanel.hidden = false;
      dom.cameraBtn.textContent = "关闭摄像头";
      dom.cameraError.hidden = true;
    } catch (error) {
      stopCamera();
      dom.cameraError.textContent = cameraErrorMessage(error);
      dom.cameraError.hidden = false;
    }
  }

  async function capturePhoto() {
    const video = dom.cameraVideo;
    if (!video || !video.videoWidth) {
      dom.cameraError.textContent = "摄像头画面尚未就绪，请稍等片刻。";
      dom.cameraError.hidden = false;
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) {
      dom.cameraError.textContent = "拍摄失败，请重试。";
      dom.cameraError.hidden = false;
      return;
    }
    const file = new File([blob], `camera_${Date.now()}.jpg`, { type: "image/jpeg" });
    stopCamera();
    if (selectFile(file)) {
      await predictCurrent();
    }
  }

  function bindEvents() {
    dom.fileInput.addEventListener("change", () => {
      const file = dom.fileInput.files && dom.fileInput.files[0];
      if (file && selectFile(file)) {
        updatePredictButton();
      }
    });

    dom.dropzone.addEventListener("click", (event) => {
      if (event.target.closest("button")) return;
      dom.fileInput.click();
    });

    dom.dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        dom.fileInput.click();
      }
    });

    ["dragenter", "dragover"].forEach((name) => {
      dom.dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        event.stopPropagation();
        dom.dropzone.classList.add("is-dragging");
      });
    });
    ["dragleave", "dragend"].forEach((name) => {
      dom.dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (!dom.dropzone.contains(event.relatedTarget)) {
          dom.dropzone.classList.remove("is-dragging");
        }
      });
    });
    dom.dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      event.stopPropagation();
      dom.dropzone.classList.remove("is-dragging");
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) {
        selectFile(file);
      }
    });

    dom.changeImageBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      dom.fileInput.click();
    });
    dom.predictBtn.addEventListener("click", predictCurrent);
    dom.tryAgainBtn.addEventListener("click", predictCurrent);
    dom.retryBtn.addEventListener("click", predictCurrent);
    dom.resetBtn.addEventListener("click", () => {
      resetUpload();
      dom.fileInput.click();
    });

    dom.cameraBtn.addEventListener("click", () => {
      if (cameraStream) {
        stopCamera();
      } else {
        openCamera();
      }
    });
    dom.captureBtn.addEventListener("click", capturePhoto);
    dom.closeCameraBtn.addEventListener("click", stopCamera);

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stopCamera();
    });
  }

  async function init() {
    dom.year.textContent = String(new Date().getFullYear());
    bindEvents();
    updatePredictButton();
    await loadHealth();
    try {
      await loadModelInfo();
    } catch (_error) {
      updatePredictButton();
    }
    loadDatasetInfo();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
