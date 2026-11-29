const els = {
  connDot: document.getElementById("connDot"),
  modeBadge: document.getElementById("modeBadge"),
  seedInput: document.getElementById("seedInput"),
  applySeedBtn: document.getElementById("applySeedBtn"),
  droneSelect: document.getElementById("droneSelect"),
  stepsGroup: document.getElementById("stepsGroup"),
  pauseBtn: document.getElementById("pauseBtn"),
  stepBtn: document.getElementById("stepBtn"),
  resetBtn: document.getElementById("resetBtn"),
  diffBtn: document.getElementById("diffBtn"),
  snapshotBtn: document.getElementById("snapshotBtn"),
  mStep: document.getElementById("mStep"),
  mInferWrap: document.getElementById("mInferWrap"),
  mInfer: document.getElementById("mInfer"),
  mFps: document.getElementById("mFps"),
  mPsnrWrap: document.getElementById("mPsnrWrap"),
  mPsnr: document.getElementById("mPsnr"),
  mMaeWrap: document.getElementById("mMaeWrap"),
  mMae: document.getElementById("mMae"),
  mDist: document.getElementById("mDist"),
  mElev: document.getElementById("mElev"),
  mAzim: document.getElementById("mAzim"),
  errorBanner: document.getElementById("errorBanner"),
  panelGrid: document.getElementById("panelGrid"),
  panelPred: document.getElementById("panelPred"),
  panelDiff: document.getElementById("panelDiff"),
  predTag: document.getElementById("predTag"),
  sliderDist: document.getElementById("sliderDist"),
  sliderHeight: document.getElementById("sliderHeight"),
  sliderElev: document.getElementById("sliderElev"),
  sliderAz: document.getElementById("sliderAz"),
  valDist: document.getElementById("valDist"),
  valHeight: document.getElementById("valHeight"),
  valElev: document.getElementById("valElev"),
  valAz: document.getElementById("valAz"),
};

const canvases = {
  robot: document.getElementById("canvas-robot"),
  gt: document.getElementById("canvas-gt"),
  pred: document.getElementById("canvas-pred"),
  diff: document.getElementById("canvas-diff"),
};

const textDecoder = new TextDecoder("utf-8");

let ws = null;
let reconnectTimer = null;
let lastMeta = null;
let knownDroneCount = 0;
let activeSlider = null;
let rendering = false;
let queuedBuffer = null;

function sendControl(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function setConnState(state) {
  els.connDot.classList.remove("online", "reconnecting");
  if (state === "online") {
    els.connDot.classList.add("online");
    els.connDot.title = "已连接";
  } else if (state === "reconnecting") {
    els.connDot.classList.add("reconnecting");
    els.connDot.title = "正在重连...";
  } else {
    els.connDot.title = "未连接";
  }
}

function syncDroneOptions(nDrones, currentIndex) {
  if (knownDroneCount !== nDrones) {
    knownDroneCount = nDrones;
    els.droneSelect.innerHTML = "";
    for (let i = 0; i < nDrones; i += 1) {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = String(i);
      els.droneSelect.appendChild(opt);
    }
  }
  if (document.activeElement !== els.droneSelect) {
    els.droneSelect.value = String(currentIndex);
  }
}

function updateLayout(hasPred, showDiff) {
  els.panelPred.classList.toggle("hidden", !hasPred);
  els.panelDiff.classList.toggle("hidden", !(hasPred && showDiff));
  els.stepsGroup.classList.toggle("hidden", !hasPred);
  els.diffBtn.classList.toggle("hidden", !hasPred);
  els.mInferWrap.classList.toggle("hidden", !hasPred);
  els.mPsnrWrap.classList.toggle("hidden", !hasPred);
  els.mMaeWrap.classList.toggle("hidden", !hasPred);

  els.panelGrid.classList.remove("cols-2", "cols-3", "cols-4");
  if (!hasPred) {
    els.panelGrid.classList.add("cols-2");
    els.modeBadge.textContent = "纯仿真";
  } else if (showDiff) {
    els.panelGrid.classList.add("cols-4");
    els.modeBadge.textContent = "推理对比";
  } else {
    els.panelGrid.classList.add("cols-3");
    els.modeBadge.textContent = "实时推理";
  }
}

function updateSlidersFromMeta(offset) {
  if (!offset) return;
  if (activeSlider !== els.sliderDist) {
    els.sliderDist.value = String(offset.d_dist);
    els.valDist.textContent = `${offset.d_dist >= 0 ? "+" : ""}${offset.d_dist.toFixed(2)} m`;
  }
  if (activeSlider !== els.sliderHeight) {
    els.sliderHeight.value = String(offset.d_height);
    els.valHeight.textContent = `${offset.d_height >= 0 ? "+" : ""}${offset.d_height.toFixed(2)} m`;
  }
  if (activeSlider !== els.sliderElev) {
    els.sliderElev.value = String(offset.d_elev);
    els.valElev.textContent = `${offset.d_elev >= 0 ? "+" : ""}${offset.d_elev.toFixed(1)}°`;
  }
  if (activeSlider !== els.sliderAz) {
    const wrapped = ((((offset.d_az + 180) % 360) + 360) % 360) - 180;
    els.sliderAz.value = String(wrapped);
    els.valAz.textContent = `${offset.d_az >= 0 ? "+" : ""}${offset.d_az.toFixed(1)}°`;
  }
}

function updateHUD(meta) {
  lastMeta = meta;
  updateLayout(Boolean(meta.has_pred), Boolean(meta.show_diff));
  syncDroneOptions(meta.n_drones || 1, meta.drone_index || 0);

  if (document.activeElement !== els.seedInput) {
    els.seedInput.value = String(meta.seed);
  }

  els.mStep.textContent = String(meta.step);
  els.mFps.textContent = meta.fps != null ? `${meta.fps.toFixed(1)}` : "--";
  els.mInfer.textContent = meta.infer_ms != null ? `${meta.infer_ms.toFixed(1)} ms` : "--";
  els.mPsnr.textContent = meta.psnr_db != null ? `${meta.psnr_db.toFixed(2)} dB` : "--";
  els.mMae.textContent = meta.mae != null ? `${meta.mae.toFixed(2)}` : "--";
  els.mDist.textContent = meta.distance_m != null ? `${meta.distance_m.toFixed(2)} m` : "--";
  els.mElev.textContent = meta.elevation_deg != null ? `${meta.elevation_deg.toFixed(1)}°` : "--";
  els.mAzim.textContent = meta.azimuth_deg != null ? `${meta.azimuth_deg.toFixed(1)}°` : "--";

  els.predTag.textContent = `${meta.sample_steps} 步采样`;
  els.pauseBtn.textContent = meta.paused ? "继续" : "暂停";
  els.pauseBtn.classList.toggle("btn-primary", !meta.paused);
  els.diffBtn.classList.toggle("btn-active", Boolean(meta.show_diff));

  for (const btn of els.stepsGroup.querySelectorAll(".seg-btn")) {
    btn.classList.toggle("active", Number(btn.dataset.steps) === Number(meta.sample_steps));
  }

  if (meta.error) {
    els.errorBanner.textContent = meta.error;
    els.errorBanner.classList.remove("hidden");
  } else {
    els.errorBanner.classList.add("hidden");
  }

  updateSlidersFromMeta(meta.offset);
}

async function renderBinaryFrame(buffer) {
  if (buffer.byteLength < 4) return;
  const view = new DataView(buffer);
  const headerLen = view.getUint32(0, false);
  const headerStart = 4;
  const headerEnd = headerStart + headerLen;
  if (headerEnd > buffer.byteLength) return;

  const meta = JSON.parse(textDecoder.decode(new Uint8Array(buffer, headerStart, headerLen)));
  updateHUD(meta);

  let cursor = headerEnd;
  const tasks = [];
  for (const seg of meta.images || []) {
    const end = cursor + seg.length;
    const canvas = canvases[seg.name];
    if (canvas && end <= buffer.byteLength) {
      const blob = new Blob([buffer.slice(cursor, end)], { type: "image/jpeg" });
      tasks.push(
        createImageBitmap(blob).then((bitmap) => {
          if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
            canvas.width = bitmap.width;
            canvas.height = bitmap.height;
          }
          const ctx = canvas.getContext("2d");
          ctx.drawImage(bitmap, 0, 0);
          bitmap.close();
        }),
      );
    }
    cursor = end;
  }
  await Promise.all(tasks);
}

async function processFrameQueue(buffer) {
  if (rendering) {
    queuedBuffer = buffer;
    return;
  }
  rendering = true;
  try {
    let next = buffer;
    while (next) {
      queuedBuffer = null;
      await renderBinaryFrame(next);
      next = queuedBuffer;
    }
  } finally {
    rendering = false;
  }
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${window.location.host}/ws`;
  setConnState("reconnecting");

  ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";

  ws.addEventListener("open", () => {
    setConnState("online");
  });

  ws.addEventListener("message", (event) => {
    if (event.data instanceof ArrayBuffer) {
      void processFrameQueue(event.data);
    }
  });

  ws.addEventListener("close", () => {
    setConnState("reconnecting");
    if (reconnectTimer) clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connectWebSocket, 1000);
  });

  ws.addEventListener("error", () => {
    ws.close();
  });
}

// 顶部按钮事件
function submitSeed() {
  const val = Number.parseInt(els.seedInput.value, 10);
  if (!Number.isNaN(val) && val >= 0) {
    sendControl({ type: "set_scene", seed: val });
    els.seedInput.blur();
  }
}

els.applySeedBtn.addEventListener("click", submitSeed);
els.seedInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    submitSeed();
  }
});

els.droneSelect.addEventListener("change", () => {
  const idx = Number.parseInt(els.droneSelect.value, 10);
  if (!Number.isNaN(idx) && idx >= 0) {
    sendControl({ type: "set_scene", drone_index: idx });
  }
});

for (const btn of els.stepsGroup.querySelectorAll(".seg-btn")) {
  btn.addEventListener("click", () => {
    const steps = Number(btn.dataset.steps);
    sendControl({ type: "set_steps", steps });
  });
}

els.pauseBtn.addEventListener("click", () => sendControl({ type: "toggle_pause" }));
els.stepBtn.addEventListener("click", () => sendControl({ type: "step_once" }));
els.resetBtn.addEventListener("click", () => sendControl({ type: "reset" }));
els.diffBtn.addEventListener("click", () => {
  const next = !(lastMeta && lastMeta.show_diff);
  sendControl({ type: "set_show_diff", show_diff: next });
});
els.snapshotBtn.addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = `/api/snapshot.png?t=${Date.now()}`;
  link.download = "";
  document.body.appendChild(link);
  link.click();
  link.remove();
});

// 画布拖拽旋转 & 滚轮缩放（使用 rAF 节流合并增量）
let pendingAz = 0;
let pendingElev = 0;
let dragFlushScheduled = false;

function scheduleDragFlush() {
  if (dragFlushScheduled) return;
  dragFlushScheduled = true;
  requestAnimationFrame(() => {
    dragFlushScheduled = false;
    if (pendingAz !== 0 || pendingElev !== 0) {
      sendControl({ type: "adjust_pose", d_az: pendingAz, d_elev: pendingElev });
      pendingAz = 0;
      pendingElev = 0;
    }
  });
}

for (const wrap of document.querySelectorAll(".canvas-wrap")) {
  let pointerId = null;
  let lastX = 0;
  let lastY = 0;

  wrap.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    pointerId = event.pointerId;
    lastX = event.clientX;
    lastY = event.clientY;
    wrap.setPointerCapture(pointerId);
    wrap.classList.add("dragging");
  });

  wrap.addEventListener("pointermove", (event) => {
    if (pointerId !== event.pointerId) return;
    const dx = event.clientX - lastX;
    const dy = event.clientY - lastY;
    lastX = event.clientX;
    lastY = event.clientY;
    pendingAz += -dx * 0.45;
    pendingElev += -dy * 0.35;
    scheduleDragFlush();
  });

  const endDrag = (event) => {
    if (pointerId !== event.pointerId) return;
    pointerId = null;
    wrap.classList.remove("dragging");
  };
  wrap.addEventListener("pointerup", endDrag);
  wrap.addEventListener("pointercancel", endDrag);

  wrap.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const delta = event.deltaY < 0 ? -0.15 : 0.15;
      sendControl({ type: "adjust_pose", d_dist: delta });
    },
    { passive: false },
  );
}

// 底部滑块双向绑定
function bindSlider(inputEl, labelEl, fieldKey, suffix, digits) {
  inputEl.addEventListener("pointerdown", () => {
    activeSlider = inputEl;
  });
  const clearActive = () => {
    if (activeSlider === inputEl) activeSlider = null;
  };
  inputEl.addEventListener("pointerup", clearActive);
  inputEl.addEventListener("change", clearActive);
  inputEl.addEventListener("input", () => {
    const value = Number.parseFloat(inputEl.value);
    labelEl.textContent = `${value >= 0 ? "+" : ""}${value.toFixed(digits)}${suffix}`;
    sendControl({ type: "set_pose", [fieldKey]: value });
  });
}

bindSlider(els.sliderDist, els.valDist, "d_dist", " m", 2);
bindSlider(els.sliderHeight, els.valHeight, "d_height", " m", 2);
bindSlider(els.sliderElev, els.valElev, "d_elev", "°", 1);
bindSlider(els.sliderAz, els.valAz, "d_az", "°", 1);

// 键盘快捷键（聚焦输入控件时不拦截）
window.addEventListener("keydown", (event) => {
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

  const key = event.key;
  if (key === " ") {
    event.preventDefault();
    sendControl({ type: "toggle_pause" });
  } else if (key === "." || key === "n" || key === "N") {
    event.preventDefault();
    sendControl({ type: "step_once" });
  } else if (key === "r" || key === "R") {
    sendControl({ type: "reset" });
  } else if (key === "d" || key === "D") {
    if (lastMeta && lastMeta.has_pred) {
      sendControl({ type: "set_show_diff", show_diff: !lastMeta.show_diff });
    }
  } else if (key === "w" || key === "W" || key === "+" || key === "=") {
    sendControl({ type: "adjust_pose", d_dist: -0.15 });
  } else if (key === "s" || key === "S" || key === "-") {
    sendControl({ type: "adjust_pose", d_dist: 0.15 });
  } else if (key === "q" || key === "Q") {
    sendControl({ type: "adjust_pose", d_height: 0.1 });
  } else if (key === "e" || key === "E") {
    sendControl({ type: "adjust_pose", d_height: -0.1 });
  } else if (key === "ArrowLeft") {
    event.preventDefault();
    sendControl({ type: "adjust_pose", d_az: -6.0 });
  } else if (key === "ArrowRight") {
    event.preventDefault();
    sendControl({ type: "adjust_pose", d_az: 6.0 });
  } else if (key === "ArrowUp") {
    event.preventDefault();
    sendControl({ type: "adjust_pose", d_elev: 4.0 });
  } else if (key === "ArrowDown") {
    event.preventDefault();
    sendControl({ type: "adjust_pose", d_elev: -4.0 });
  } else if (key === "1" || key === "2" || key === "4") {
    if (lastMeta && lastMeta.has_pred) {
      sendControl({ type: "set_steps", steps: Number(key) });
    }
  }
});

connectWebSocket();
