(() => {
  const $ = (id) => document.getElementById(id);
  const JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"];
  let lastState = null;
  let slidersReady = false;
  let userDragging = false;
  let lastProgramSig = "";
  let lastSceneKey = "";
  let sceneLoading = false;
  let connectingLocal = false;
  let activeJogBtn = null;
  let jogHoldTimer = null;
  let jogHeartbeatTimer = null;
  let jogHolding = false;
  let gripUserEdited = false;
  const clientLogs = [];
  const viewer = new window.SO101Viewer3D($("canvas3d"), $("canvasHud"), $("loading3d"));

  const applyResp = (d) => { if (d && d.state) updateUI(d.state); };

  async function refreshScene(floorZ = null, force = false) {
    if (sceneLoading && !force) return;
    sceneLoading = true;
    try {
      const q = floorZ === null ? "" : `?floor_z_m=${encodeURIComponent(floorZ)}`;
      const { scene } = await api(`/api/model/scene${q}`);
      if (force || !viewer.geoms.length) {
        await viewer.loadScene(scene);
      } else {
        viewer.updateDome(scene.dome);
      }
    } catch (e) {
      showError(e);
    } finally {
      sceneLoading = false;
    }
  }

  async function api(path, method = "GET", body = null, timeoutMs = 0) {
    const opts = { method, headers: { "Content-Type": "application/json" } };
    if (body !== null) opts.body = JSON.stringify(body);
    let timer = null;
    if (timeoutMs > 0 && typeof AbortController !== "undefined") {
      const ac = new AbortController();
      opts.signal = ac.signal;
      timer = setTimeout(() => ac.abort(), timeoutMs);
    }
    try {
      const res = await fetch(path, opts);
      const data = await res.json().catch(() => ({ ok: false, error: res.statusText || "Invalid JSON response" }));
      if (!data.ok) throw new Error(data.error || "Request failed");
      return data;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  function showError(err) {
    clientLogs.push({
      time: new Date().toTimeString().slice(0, 8),
      level: "error",
      message: String(err?.message || err),
    });
    if (clientLogs.length > 20) clientLogs.shift();
    const box = $("logBox");
    const div = document.createElement("div");
    div.className = "log-line error";
    div.innerHTML = `<span>${clientLogs[clientLogs.length - 1].time}</span>${clientLogs[clientLogs.length - 1].message}`;
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
  }

  function initSliders(limitsDeg) {
    const host = $("jointSliders");
    host.innerHTML = "";
    JOINTS.forEach((name, idx) => {
      const [lo, hi] = limitsDeg[idx] || [-110, 110];
      const row = document.createElement("div");
      row.className = "slider-item";
      row.innerHTML = `
        <span>${name.replace("_", " ")}</span>
        <input type="range" min="${Math.ceil(lo)}" max="${Math.floor(hi)}" step="0.5" value="0" data-j="${idx}">
        <strong id="jval_${idx}">0.0°</strong>`;
      const inp = row.querySelector("input");
      inp.addEventListener("pointerdown", () => { userDragging = true; });
      inp.addEventListener("pointerup", () => { userDragging = false; });
      inp.addEventListener("input", () => {
        $(`jval_${idx}`).textContent = `${Number(inp.value).toFixed(1)}°`;
        if (lastState && lastState.mode === "sim" && lastState.teach_mode && !lastState.busy) {
          sendManualPose();
        }
      });
      host.appendChild(row);
    });
    slidersReady = true;
  }

  function getSliderDeg() {
    return Array.from(document.querySelectorAll("#jointSliders input")).map((el) => Number(el.value));
  }

  function syncSliders(qDeg) {
    if (!qDeg) return;
    qDeg.forEach((v, i) => {
      const el = document.querySelector(`#jointSliders input[data-j="${i}"]`);
      if (el) { el.value = v; $(`jval_${i}`).textContent = `${v.toFixed(1)}°`; }
    });
  }

  let manualTimer = null;
  function sendManualPose() {
    clearTimeout(manualTimer);
    manualTimer = setTimeout(async () => {
      try {
        await api("/api/manual-pose", "POST", { q_deg: getSliderDeg(), gripper_pct: Number($("gripSlider").value) });
      } catch (e) { /* ignore transient drag errors */ }
    }, 35);
  }

  function renderPoints(program, connected, busy) {
    const host = $("pointsList");
    const pts = program.points || [];
    if (!pts.length) {
      host.innerHTML = `<div class="empty">No points recorded yet. Move the arm and record a PICK or DROP point.</div>`;
      return;
    }
    host.innerHTML = "";
    pts.forEach((pt, idx) => {
      const card = document.createElement("div");
      card.className = `pt-card ${pt.kind}`;
      const xyz = pt.xyz_m.map((v) => (v * 1000).toFixed(0)).join(", ");
      const gripInfo = pt.kind === "pick"
        ? `Grip ${pt.gripper_pct.toFixed(0)}% @ ${pt.grip_strength_pct.toFixed(0)}% · Clear +${(pt.clearance_m * 1000).toFixed(0)}mm`
        : pt.kind === "drop"
          ? `Open ${pt.open_pct.toFixed(0)}% · Clear +${(pt.clearance_m * 1000).toFixed(0)}mm`
          : "Direct transit";
      const tagClass = pt.kind === "pick" ? "tag-sky" : pt.kind === "drop" ? "tag-pink" : "tag-grey";
      card.innerHTML = `
        <div class="pt-top">
          <div class="pt-title-wrap">
            <span class="pt-title">${idx + 1}. ${pt.name}</span>
            <span class="tag ${tagClass}">${pt.kind.toUpperCase()}</span>
          </div>
          <div class="pt-actions">
            <button class="row-link-btn" data-act="up" ${idx === 0 ? "disabled" : ""} aria-label="Move up">↑</button>
            <button class="row-link-btn" data-act="down" ${idx === pts.length - 1 ? "disabled" : ""} aria-label="Move down">↓</button>
            <button class="row-link-btn" data-act="goto" ${!connected || busy ? "disabled" : ""}>Go</button>
            <button class="row-link-btn" data-act="del" aria-label="Delete point">✕</button>
          </div>
        </div>
        <div class="pt-meta">XYZ [${xyz}] mm · ${gripInfo}</div>`;
      card.querySelector('[data-act="up"]').onclick = () => reorder(pts, idx, idx - 1);
      card.querySelector('[data-act="down"]').onclick = () => reorder(pts, idx, idx + 1);
      card.querySelector('[data-act="goto"]').onclick = () => api(`/api/program/points/${pt.id}/goto`, "POST").then(applyResp).catch(showError);
      card.querySelector('[data-act="del"]').onclick = () => api(`/api/program/points/${pt.id}`, "DELETE").then(applyResp).catch(showError);
      host.appendChild(card);
    });
  }

  async function reorder(pts, from, to) {
    const ids = pts.map((p) => p.id);
    const [item] = ids.splice(from, 1);
    ids.splice(to, 0, item);
    await api("/api/program/points/reorder", "POST", { ordered_ids: ids }).then(applyResp).catch(showError);
  }

  function updateUI(state) {
    lastState = state;
    if (!slidersReady && state.joint_limits_deg) initSliders(state.joint_limits_deg);

    const conn = state.connected, busy = state.busy, teach = state.teach_mode;
    const isConnecting = Boolean(state.connecting || connectingLocal);
    $("statusDot").className = `status-dot ${(busy || isConnecting) ? "busy" : conn ? "on" : ""}`;
    $("modeBadge").textContent = conn ? (state.mode === "hardware" ? `HW ${state.port}` : "MUJOCO SIM") : (isConnecting ? "CONNECTING..." : "DISCONNECTED");
    $("modeBadge").classList.toggle("connected", conn);
    $("teachBadge").classList.toggle("hidden", !teach);
    $("faultBadge").classList.toggle("hidden", !state.faulted);
    $("btnRecover").classList.toggle("hidden", !state.faulted);
    $("btnConnect").classList.toggle("hidden", conn);
    $("btnConnect").disabled = isConnecting;
    $("btnConnect").textContent = isConnecting ? "Connecting…" : "Connect";
    $("btnDisconnect").classList.toggle("hidden", !conn);
    $("btnTeach").disabled = !conn || busy;
    $("btnTeach").classList.toggle("active", teach);
    $("btnTeach").textContent = teach ? "Teach Mode: ON" : "Teach Mode: OFF";
    $("btnStop").disabled = !conn || !busy;
    $("btnEstop").disabled = !conn;
    $("taskLabel").textContent = isConnecting ? "Connecting…" : busy ? `Running: ${state.active_task}` : teach ? "Free-drive active" : "Idle";
    const sliderHint = $("sliderHint");
    if (sliderHint) sliderHint.textContent = (state.mode === "sim" && teach) ? "Live pose (drag to teach)" : "Joints [deg]";

    ["btnRecPick", "btnRecDrop", "btnRecWp", "btnSetBase", "btnSyncSliders", "btnPreview"].forEach((id) => { $(id).disabled = !conn || busy; });
    ["btnMoveJoints", "btnMoveXyz", "btnGoBase", "btnRun", "btnGripApply", "btnGripOpen", "btnGripClose"].forEach((id) => {
      $(id).disabled = !conn || busy || (teach && id !== "btnGripApply" ? true : teach && state.mode === "hardware");
    });
    document.querySelectorAll(".jog").forEach((b) => {
      b.disabled = !conn || teach || (busy && b !== activeJogBtn);
    });

    if (Array.isArray(state.ee_xyz_mm) && state.ee_xyz_mm.every((v) => v !== null && Number.isFinite(v))) {
      $("telXyz").textContent = state.ee_xyz_mm.map((v) => v.toFixed(1)).join(", ");
    }
    $("telGrip").textContent = conn && Number.isFinite(state.gripper_pct) ? `${state.gripper_pct.toFixed(0)}%` : "—";
    if (teach && Number.isFinite(state.gripper_pct)) {
      const liveGrip = Math.round(state.gripper_pct);
      if (!gripUserEdited && document.activeElement !== $("ptGrip")) {
        $("ptGrip").value = liveGrip;
      }
      if (state.mode === "hardware" && document.activeElement !== $("gripSlider")) {
        $("gripSlider").value = liveGrip;
        $("gripSliderVal").textContent = `${liveGrip}%`;
      }
    }
    const volts = Array.isArray(state.voltage_v) ? state.voltage_v.filter((v) => v !== null && Number.isFinite(v)) : [];
    $("telVolt").textContent = volts.length ? `${Math.min(...volts).toFixed(1)} V` : "—";
    const temps = Array.isArray(state.temp_c) ? state.temp_c.filter((v) => v !== null && Number.isFinite(v)) : [];
    $("telTemp").textContent = temps.length ? `${Math.max(...temps).toFixed(0)} °C` : "—";
    const curs = Array.isArray(state.current_ma) ? state.current_ma.filter((v) => v !== null && Number.isFinite(v)) : [];
    $("telCur").textContent = curs.length ? `${Math.max(...curs).toFixed(0)} mA` : "—";
    $("telLat").textContent = Number.isFinite(state.comm_latency_ms) ? `${state.comm_latency_ms.toFixed(2)} ms` : "—";

    if (Array.isArray(state.q_deg) && state.q_deg.every((v) => v !== null && Number.isFinite(v))) {
      $("jointsReadout").innerHTML = state.q_deg.map((v, i) =>
        `<div class="j-chip"><span>${JOINTS[i].replace("shoulder_", "sh_").replace("wrist_", "wr_")}</span><strong>${v.toFixed(1)}°</strong></div>`
      ).join("");
      if (!userDragging && (busy || (teach && state.mode === "hardware"))) syncSliders(state.q_deg);
    }

    const sig = JSON.stringify([state.program.points, conn, busy]);
    if (sig !== lastProgramSig) {
      lastProgramSig = sig;
      renderPoints(state.program, conn, busy);
      $("progName").value = state.program.name;
      $("progSpeed").value = state.program.speed_scale;
      $("progFloor").value = Math.round(state.program.floor_z_m * 1000);
      $("progLoops").value = state.program.loops;
      $("progReturnBase").checked = state.program.return_to_base;
    }

    const sel = $("loadSelect");
    const curSel = sel.value;
    const opts = (state.saved_programs || []).map((n) => `<option value="${n}">${n}</option>`).join("");
    if (sel.innerHTML !== opts) { sel.innerHTML = opts; if (curSel) sel.value = curSel; }

    const logBox = $("logBox");
    const mergedLogs = [...(state.logs || []), ...clientLogs];
    const logHtml = mergedLogs.map((l) => `<div class="log-line ${l.level}"><span>${l.time}</span>${l.message}</div>`).join("");
    if (logBox.innerHTML !== logHtml) { logBox.innerHTML = logHtml; logBox.scrollTop = logBox.scrollHeight; }

    viewer.updateState(state);
    const sceneKey = `${state.mode}|${state.floor_z_m}|${JSON.stringify(state.joint_limits_deg?.[0])}`;
    if (sceneKey !== lastSceneKey) {
      const firstInit = lastSceneKey === "";
      lastSceneKey = sceneKey;
      if (!firstInit) refreshScene(state.floor_z_m);
    }
  }

  async function record(kind) {
    try {
      const useLiveGrip = Boolean(lastState?.teach_mode && !gripUserEdited);
      const d = await api("/api/program/points", "POST", {
        kind,
        name: $("ptName").value.trim(),
        gripper_pct: useLiveGrip ? null : Number($("ptGrip").value),
        grip_strength_pct: Number($("ptStrength").value),
        open_pct: Number($("ptOpen").value),
        clearance_mm: Number($("ptClearance").value),
        dwell_s: Number($("ptDwell").value),
      });
      $("ptName").value = "";
      gripUserEdited = false;
      applyResp(d);
    } catch (e) { showError(e); }
  }

  function wire() {
    document.querySelectorAll(".cam-btn").forEach((b) => {
      b.onclick = () => {
        document.querySelectorAll(".cam-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        viewer.setView(b.dataset.view);
      };
    });
    $("chkDome").onchange = () => { viewer.showDome = $("chkDome").checked; };
    $("chkLabels").onchange = () => { viewer.showLabels = $("chkLabels").checked; };
    $("chkAxes").onchange = () => { viewer.showAxes = $("chkAxes").checked; };

    $("btnConnect").onclick = async () => {
      if (connectingLocal) return;
      connectingLocal = true;
      $("btnConnect").disabled = true;
      $("btnConnect").textContent = "Connecting…";
      $("taskLabel").textContent = "Connecting…";
      $("modeBadge").textContent = "CONNECTING...";
      $("statusDot").className = "status-dot busy";
      try {
        const d = await api("/api/connect", "POST", {
          mode: $("modeSelect").value, port: $("portInput").value.trim(), robot_id: $("idInput").value.trim(),
        });
        connectingLocal = false;
        updateUI(d.state);
        if (d.state.joint_limits_deg) initSliders(d.state.joint_limits_deg);
        if (d.state.q_deg) syncSliders(d.state.q_deg);
        if (Array.isArray(d.state.ee_xyz_mm) && d.state.ee_xyz_mm.every((v) => v !== null && Number.isFinite(v))) {
          [$("cmdX").value, $("cmdY").value, $("cmdZ").value] = d.state.ee_xyz_mm.map((v) => v.toFixed(0));
        }
      } catch (e) {
        showError(e);
      } finally {
        connectingLocal = false;
        $("btnConnect").disabled = false;
        $("btnConnect").textContent = "Connect";
        if (lastState && !lastState.connected) {
          $("modeBadge").textContent = "DISCONNECTED";
          $("statusDot").className = "status-dot";
          $("taskLabel").textContent = "Idle";
        }
      }
    };
    $("btnDisconnect").onclick = () => api("/api/disconnect", "POST").then(applyResp).catch(showError);
    $("btnTeach").onclick = () => {
      gripUserEdited = false;
      api("/api/teach-mode", "POST", { enabled: !lastState?.teach_mode }).then(applyResp).catch(showError);
    };
    $("btnStop").onclick = () => api("/api/stop", "POST").then(applyResp).catch(showError);
    $("btnEstop").onclick = () => api("/api/emergency-stop", "POST").then(applyResp).catch(showError);
    $("btnRecover").onclick = () => api("/api/recover", "POST").then(applyResp).catch(showError);

    $("btnRecPick").onclick = () => record("pick");
    $("btnRecDrop").onclick = () => record("drop");
    $("btnRecWp").onclick = () => record("waypoint");
    $("btnSetBase").onclick = () => api("/api/program/base", "POST").then(applyResp).catch(showError);

    $("btnSyncSliders").onclick = () => { if (lastState?.q_deg) syncSliders(lastState.q_deg); };
    $("btnMoveJoints").onclick = () => api("/api/move/joints", "POST", { q_deg: getSliderDeg() }).then(applyResp).catch(showError);

    $("ptGrip").addEventListener("input", () => { gripUserEdited = true; });
    $("gripSlider").oninput = () => {
      $("gripSliderVal").textContent = `${$("gripSlider").value}%`;
      if (lastState?.mode === "sim" && lastState?.teach_mode && !lastState?.busy) {
        gripUserEdited = false;
        $("ptGrip").value = $("gripSlider").value;
        sendManualPose();
      }
    };
    $("btnGripApply").onclick = () => api("/api/gripper", "POST", {
      value_pct: Number($("gripSlider").value), strength_pct: Number($("ptStrength").value),
    }).then(applyResp).catch(showError);
    $("btnGripOpen").onclick = () => {
      const v = Number($("ptOpen").value); $("gripSlider").value = v; $("gripSliderVal").textContent = `${v}%`;
      api("/api/gripper", "POST", { value_pct: v, strength_pct: 50 }).then(applyResp).catch(showError);
    };
    $("btnGripClose").onclick = () => {
      const v = Number($("ptGrip").value); $("gripSlider").value = v; $("gripSliderVal").textContent = `${v}%`;
      api("/api/gripper", "POST", { value_pct: v, strength_pct: Number($("ptStrength").value) }).then(applyResp).catch(showError);
    };

    $("btnMoveXyz").onclick = () => api("/api/move/cartesian", "POST", {
      xyz_mm: [Number($("cmdX").value), Number($("cmdY").value), Number($("cmdZ").value)],
    }).then(applyResp).catch(showError);
    const stopJog = (fromRelease) => {
      clearTimeout(jogHoldTimer);
      jogHoldTimer = null;
      clearInterval(jogHeartbeatTimer);
      jogHeartbeatTimer = null;
      const btn = activeJogBtn;
      if (!btn) return;
      btn.classList.remove("holding");
      activeJogBtn = null;
      if (jogHolding) {
        jogHolding = false;
        api("/api/jog/stop", "POST").then((d) => {
          applyResp(d);
          if (Array.isArray(d?.state?.ee_xyz_mm) && d.state.ee_xyz_mm.every((v) => v !== null && Number.isFinite(v))) {
            [$("cmdX").value, $("cmdY").value, $("cmdZ").value] = d.state.ee_xyz_mm.map((v) => v.toFixed(0));
          }
        }).catch(showError);
      } else if (fromRelease && lastState?.connected && !lastState?.busy && !lastState?.teach_mode) {
        api("/api/jog", "POST", { delta_mm: btn.dataset.d.split(",").map(Number) }).then(applyResp).catch(showError);
      }
    };
    window.addEventListener("blur", () => stopJog(false));
    document.querySelectorAll(".jog").forEach((b) => {
      b.addEventListener("pointerdown", (e) => {
        if (b.disabled || !lastState?.connected || lastState?.busy || lastState?.teach_mode) return;
        e.preventDefault();
        if (b.setPointerCapture) {
          try { b.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
        }
        activeJogBtn = b;
        jogHolding = false;
        clearTimeout(jogHoldTimer);
        jogHoldTimer = setTimeout(() => {
          if (activeJogBtn !== b) return;
          jogHolding = true;
          b.classList.add("holding");
          const d = b.dataset.d.split(",").map(Number);
          const mag = Math.hypot(d[0], d[1], d[2]) || 1;
          api("/api/jog/start", "POST", { direction: [d[0] / mag, d[1] / mag, d[2] / mag] })
            .then(applyResp)
            .catch((err) => {
              showError(err);
              stopJog(false);
            });
          clearInterval(jogHeartbeatTimer);
          jogHeartbeatTimer = setInterval(() => {
            if (jogHolding) api("/api/jog/heartbeat", "POST").catch(() => {});
          }, 400);
        }, 220);
      });
      b.addEventListener("pointerup", () => stopJog(true));
      b.addEventListener("pointercancel", () => stopJog(false));
      b.addEventListener("lostpointercapture", () => stopJog(false));
    });

    const pushSettings = () => api("/api/program/settings", "POST", {
      name: $("progName").value, speed_scale: Number($("progSpeed").value),
      floor_z_mm: Number($("progFloor").value), loops: Number($("progLoops").value),
      return_to_base: $("progReturnBase").checked,
    }).catch(showError);
    $("btnApplySettings").onclick = pushSettings;
    $("btnSaveProg").onclick = async () => { await pushSettings(); api("/api/programs/save", "POST", { name: $("progName").value }).catch(showError); };
    $("btnLoadProg").onclick = () => { if ($("loadSelect").value) api("/api/programs/load", "POST", { name: $("loadSelect").value }).then(applyResp).catch(showError); };
    $("btnGoBase").onclick = () => api("/api/base/go", "POST").then(applyResp).catch(showError);
    $("btnRun").onclick = async () => { await pushSettings(); api("/api/program/run", "POST").then(applyResp).catch(showError); };
    $("btnPreview").onclick = async () => {
      try {
        await pushSettings();
        const { preview } = await api("/api/program/preview", "POST");
        const box = $("previewBox");
        box.classList.remove("hidden");
        box.innerHTML = preview.points.map((p) =>
          `<div class="${p.ok ? "ok" : "bad"}">${p.ok ? "✓" : "✕"} ${p.name} (${p.kind}): up +${p.clearance_mm}mm [${p.strategy}], floor ${p.floor_clearance_mm}mm, tau ${p.peak_torque_nm} N·m ${p.error}</div>`
        ).join("") || `<div class="ok">No points to validate.</div>`;
      } catch (e) { showError(e); }
    };
  }

  async function poll() {
    try {
      const { state } = await api("/api/state", "GET", null, 4000);
      updateUI(state);
    } catch (_) { /* retry next tick */ }
    setTimeout(poll, (lastState?.busy || lastState?.connecting || connectingLocal) ? 60 : 200);
  }

  wire();
  refreshScene(null, true);
  poll();
})();
