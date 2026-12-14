(() => {
  const $ = (id) => document.getElementById(id);

  let selectedStage = "stage0";
  let lastStatus = null;
  let lastActiveResetPose = null;
  let resetPending = false;
  let autoHudTimer = null;
  let lastDryResult = null;
  let lastCompareResult = null;
  let lastAblationResult = null;
  let trialFilter = "all";
  const promptedTrialIds = new Set();

  // Trajectory view state (default: project onto initial head image)
  let trajViewMode = "image";
  let lastPlotState = null;
  let trajBgLoaded = false;
  let trajBgTs = 0;
  const trajBgImg = new Image();
  trajBgImg.onload = () => {
    trajBgLoaded = true;
    redrawCurrentPlot();
  };
  trajBgImg.onerror = () => {
    trajBgLoaded = false;
    redrawCurrentPlot();
  };
  function loadTrajBg(ts) {
    const nextTs = ts || Date.now();
    trajBgTs = nextTs;
    trajBgImg.src = `/api/traj_bg_image?t=${nextTs}`;
  }

  // Dual / Tri synchronized player state
  const dual = {
    open: false,
    playing: false,
    trialId: null,
    imageOnly: false,
    leftSrc: null,
    midSrc: null,
    right3ViewSrc: null,
    rightHeadSrc: null,
    rightImageUrl: null,
    rightView: "3view",
    leftInfo: null,
    midInfo: null,
    rightInfo: null,
    progress: 0.0, // 0..1 when sync=progress, or elapsed seconds when sync=seconds
    syncMode: "progress",
    speed: 1.0,
    timer: null,
    lastTick: 0,
    busyL: false,
    busyM: false,
    busyR: false,
    lastIdxL: -1,
    lastIdxM: -1,
    lastIdxR: -1,
  };
  const promptVideoCacheByUid = {};
  const promptEnsureInFlight = {};

  function showToast(msg, isErr = false) {
    const el = $("toast-bar");
    el.textContent = msg;
    el.className = isErr ? "toast err" : "toast";
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.add("hidden"), 4500);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const view = btn.dataset.view;
      $("viewport-tri").classList.toggle("hidden", view !== "tri");
      $("viewport-hud").classList.toggle("hidden", view !== "hud");
      $("viewport-sbs").classList.toggle("hidden", view !== "sbs");
      $("viewport-head").classList.toggle("hidden", view !== "head");
      updateLiveSbsPrompt(view === "sbs");
    });
  });

  function ensurePromptVideo(uid) {
    if (!uid || promptVideoCacheByUid[uid] || promptEnsureInFlight[uid]) return;
    promptEnsureInFlight[uid] = true;
    api("/api/prompt/ensure_video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ episode_uid: uid }),
    })
      .then((res) => {
        if (res && res.rel_src) {
          promptVideoCacheByUid[uid] = res.rel_src;
          if (!$("viewport-sbs").classList.contains("hidden")) {
            updateLiveSbsPrompt(true);
          }
        }
      })
      .catch(() => {})
      .finally(() => {
        delete promptEnsureInFlight[uid];
      });
  }

  function updateLiveSbsPrompt(isSbsActive) {
    const meta = lastStatus && lastStatus.active_prompt_meta;
    const img = $("img-sbs-prompt");
    const ph = $("sbs-prompt-placeholder");
    if (!meta || !isSbsActive) {
      if (!isSbsActive && img.dataset.streamSrc) {
        img.src = "/api/hud_image";
        img.dataset.streamSrc = "";
      }
      return;
    }
    let relSrc = null;
    if (meta.kind === "episode_uid") {
      relSrc = (lastStatus && lastStatus.active_prompt_video_src) || promptVideoCacheByUid[meta.prompt_id] || null;
      if (!relSrc && meta.prompt_id) ensurePromptVideo(meta.prompt_id);
    }

    if (relSrc) {
      const target = `/stream/video_loop?src=${encodeURIComponent(relSrc)}&fps=15&w=640`;
      if (img.dataset.streamSrc !== target) {
        img.src = target;
        img.dataset.streamSrc = target;
      }
      img.classList.remove("hidden");
      ph.classList.add("hidden");
      $("sbs-prompt-label").textContent = `DEMO PROMPT · ${meta.prompt_id || "-"}`;
    } else {
      img.dataset.streamSrc = "";
      img.classList.add("hidden");
      ph.classList.remove("hidden");
      $("sbs-prompt-label").textContent = `DEMO PROMPT · ${meta.prompt_id || "episode_uid"}`;
      $("sbs-uid-text").textContent = `${meta.prompt_id || "-"} (${meta.task_key || ""})`;
    }
  }

  // CFG sync
  function setCfg(val) {
    const v = Number(val).toFixed(1);
    $("param-cfg").value = v;
    $("cfg-val").textContent = v;
    document.querySelectorAll(".btn-chip[data-cfg]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.cfg).toFixed(1) === v);
    });
  }
  $("param-cfg").addEventListener("input", (e) => setCfg(e.target.value));
  document.querySelectorAll(".btn-chip[data-cfg]").forEach((b) => {
    b.addEventListener("click", () => setCfg(b.dataset.cfg));
  });

  // Video denoise k sync
  function setKVideo(val) {
    const k = Math.max(0, Math.min(50, Math.round(Number(val) || 0)));
    $("param-k-video").value = String(k);
    document.querySelectorAll(".btn-chip[data-kvideo]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.kvideo) === k);
    });
  }
  $("param-k-video").addEventListener("input", (e) => setKVideo(e.target.value));
  document.querySelectorAll(".btn-chip[data-kvideo]").forEach((b) => {
    b.addEventListener("click", () => setKVideo(b.dataset.kvideo));
  });

  function syncHorizonInputs() {
    const adaptive = Boolean($("chk-adaptive-horizon").checked);
    $("param-horizon").disabled = adaptive;
    $("param-pre-horizon").disabled = !adaptive;
    $("param-post-horizon").disabled = !adaptive;
  }
  $("chk-adaptive-horizon").addEventListener("change", syncHorizonInputs);
  syncHorizonInputs();

  // Safety gate
  $("chk-safety").addEventListener("change", (e) => {
    $("btn-live-start").disabled = !e.target.checked;
  });

  // E-STOP
  async function triggerEstop() {
    try {
      const res = await api("/api/robot/estop", { method: "POST" });
      showToast(`已触发紧急停止 (${(res.actions || []).join(", ") || "ok"})`, true);
      refreshStatus();
    } catch (err) {
      showToast("急停请求失败: " + err.message, true);
    }
  }
  $("btn-estop").addEventListener("click", triggerEstop);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (dual.open) closeDualModal();
      else triggerEstop();
    }
  });

  // Workspace alignment
  const dzChips = document.querySelectorAll("[data-dz]");
  const alignResult = $("align-result-text");
  const zeroResult = alignResult.textContent;
  const alignControls = $("align-panel").querySelectorAll("input, button");

  let alignPending = false;
  let autoResultKey = "";
  let lastHudRefresh = 0;

  function updateAlignControls(pending = alignPending) {
    alignPending = pending;
    const busy = pending || !lastStatus || lastStatus.job_state !== "IDLE";
    alignControls.forEach(el => el.disabled = busy);
    $("btn-reset-init").disabled = busy || resetPending || !lastActiveResetPose || !!lastActiveResetPose.error;
  }

  function showAutoAlign(result, available) {
    const box = $("auto-align-preview-box");
    const img = $("auto-align-preview-img");
    const pct = value => value == null ? "—" : (100 * value).toFixed(1) + "%";
    const rec = result && result.recommended;
    const after = rec ? rec.predicted_goal_score : result && result.after && result.after.goal_score;
    const before = result && result.before && result.before.goal_score;
    const score = `${rec ? "预测" : "实测"} GOAL ${pct(before)} → ${pct(after)}`;
    const parts = [];
    if (result) {
      parts.push(score);
      if (rec) {
        const e = rec.ik_errors;
        parts.push(`ΔXYZ=[${rec.dx_cm}, ${rec.dy_cm}, ${rec.dz_cm}] cm`,
          `IK 误差 · 腰 ${e.torso_pos_mm} mm / ${e.torso_rot_deg}° · 左 ${e.left_pos_mm} mm · 右 ${e.right_pos_mm} mm`);
      } else {
        parts.push(({ completed: "已完成", stopped: "已停止", error: "失败" })[result.status], result.error);
      }
      parts.push(...result.guidance);
    } else if (available) {
      parts.push("自动对齐进行中 · 预测预览");
    }
    const summary = parts.filter(Boolean).join(" · ");
    $("auto-align-summary").textContent = summary;
    box.classList.toggle("hidden", !result && !available);
    img.hidden = !available;
    if (available) img.src = "/api/align/auto_preview_image?t=" + Date.now();
    return summary;
  }

  $("btn-align-auto-preview").addEventListener("click", async () => {
    updateAlignControls(true);
    alignResult.textContent = "正在测算 HUD 对齐…";
    try {
      const { result } = await api("/api/align/auto_preview", { method: "POST" });
      setAlignInputs({ ...result.recommended, apply_to_policy: $("align-apply-policy").checked });
      alignResult.textContent = "仅预览，未保存 · " + showAutoAlign(result, true);
    } catch (err) {
      alignResult.textContent = "测算失败 · " + err.message;
      showToast(err.message, true);
    } finally {
      updateAlignControls(false);
    }
  });

  $("btn-align-auto-run").addEventListener("click", async () => {
    if (!confirm("仅在安全小范围内移动上半身 IK 调整相机视角（ΔX∈[-3,3], ΔY∈[-4,4], ΔZ∈[-2,4] cm，底盘全程锁死，并强制关闭「推理同步偏移」），将自动测算并微调到最优 HUD 对齐位置。\n\n请先确认机器人前方与桌沿之间留有足够净空。\n确认开始一键自动对齐 HUD？")) return;
    updateAlignControls(true);
    try {
      await api("/api/align/auto_run", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ objective: "goal", apply_to_policy: false }),
      });
      showToast("已启动上半身 HUD 自动对齐");
      lastStatus.job_state = "AUTO_ALIGN";
      await refreshStatus();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      updateAlignControls(false);
    }
  });

  function resetOffset(pose) {
    return pose.offset_cm && pose.offset_cm.some(v => v !== 0)
      ? ` | ΔXYZ=[${pose.offset_cm.join(", ")}]cm` : "";
  }

  function updateAlignBadge(a) {
    $("align-active-badge").textContent =
      `Δ=[${a.dx_cm}, ${a.dy_cm}, ${a.dz_cm}]cm · ${a.apply_to_policy ? "策略同步" : "仅复位"}`;
  }

  function syncDzChips() {
    const value = $("align-dz").value;
    dzChips.forEach(chip => {
      const active = value !== "" && Number(value) === Number(chip.dataset.dz);
      chip.classList.toggle("active", active);
      chip.setAttribute("aria-pressed", String(active));
    });
  }
  $("align-dz").addEventListener("input", syncDzChips);
  dzChips.forEach(chip => chip.addEventListener("click", () => {
    $("align-dz").value = chip.dataset.dz;
    syncDzChips();
  }));

  function setAlignInputs(a) {
    $("align-dx").value = a.dx_cm;
    $("align-dy").value = a.dy_cm;
    $("align-dz").value = a.dz_cm;
    $("align-apply-policy").checked = Boolean(a && a.apply_to_policy);
    syncDzChips();
  }

  function formatAlignPose(pose) {
    const xyz = arr => arr.map(v => Number(v.toFixed(4))).join(", ");
    return `${pose.pose_id}${resetOffset(pose)}\nXYZ (m) · torso=[${xyz(pose.torso_xyz)}] · L=[${xyz(pose.left_xyz)}] · R=[${xyz(pose.right_xyz)}]`;
  }

  function showSavedAlign({ workspace_align: a, active_reset_pose: pose }) {
    setAlignInputs(a);
    updateAlignBadge(a);
    alignResult.textContent = a.dx_cm || a.dy_cm || a.dz_cm
      ? `已应用 · ${pose ? formatAlignPose(pose) : $("align-active-badge").textContent}` : zeroResult;
  }

  async function loadWorkspaceAlign() {
    updateAlignControls(true);
    try {
      showSavedAlign(await api("/api/align"));
    } catch (err) {
      alignResult.textContent = "读取对齐失败: " + err.message;
    } finally {
      updateAlignControls(false);
    }
  }

  async function submitAlign(previewOnly) {
    const inputs = [$("align-dx"), $("align-dy"), $("align-dz")];
    if (!inputs.every(input => input.reportValidity())) return;
    const [dx_cm, dy_cm, dz_cm] = inputs.map(input => Number(input.value));
    const body = { dx_cm, dy_cm, dz_cm };
    if (!previewOnly) body.apply_to_policy = $("align-apply-policy").checked;
    updateAlignControls(true);
    try {
      const res = await api(previewOnly ? "/api/align/preview" : "/api/align", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (previewOnly) {
        const p = res.preview;
        const e = p.ik_errors || p.errors || {};
        const metric = (value, unit) => value == null ? "不可用" : `${Number(value.toFixed(3))} ${unit}`;
        alignResult.textContent = `IK 预检 · ${formatAlignPose(p)}\n` +
          `误差 · torso ${metric(e.torso_pos_mm, "mm")} / ${metric(e.torso_rot_deg, "deg")} · L ${metric(e.left_pos_mm, "mm")} · R ${metric(e.right_pos_mm, "mm")}\n` +
          `非夹爪最大关节差 ${metric(p.max_non_grip_diff_rad, "rad")} · 预计时长 ${metric(p.planned_duration_s, "s")}`;
      } else {
        showSavedAlign(res);
        showToast("已应用工作空间对齐");
        await refreshStatus();
      }
    } catch (err) {
      alignResult.textContent = (previewOnly ? "IK 预检失败: " : "应用对齐失败: ") + err.message;
      showToast(alignResult.textContent, true);
    } finally {
      updateAlignControls(false);
    }
  }

  $("btn-align-preview").addEventListener("click", () => submitAlign(true));
  $("btn-align-apply").addEventListener("click", () => submitAlign(false));
  $("btn-align-zero").addEventListener("click", () => {
    setAlignInputs({ dx_cm: 0, dy_cm: 0, dz_cm: 0, apply_to_policy: false });
    return submitAlign(false);
  });

  // Reset upper body
  const resetButton = $("btn-reset-init");
  resetButton.addEventListener("click", async () => {
    const target = lastActiveResetPose;
    if (!target || resetButton.disabled) return;
    if (!confirm(
      `复位目标: ${target.pose_id}${resetOffset(target)}\ntorso_xyz (m): ${JSON.stringify(target.torso_xyz)}\n\n` +
      "仅移动上半身，底盘锁死。请先确认机器人前方与桌沿之间留有约 20 cm 的净空。\n确认净空充足并开始复位？"
    )) return;
    resetPending = true;
    resetButton.disabled = true;
    try {
      const res = await api("/api/robot/reset_init", { method: "POST" });
      showToast(`已启动上半身复位 → ${(res.reset_pose && res.reset_pose.pose_id) || "pnp_0827"}（底盘锁死）...`);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      resetPending = false;
      refreshStatus();
    }
  });

  // HUD refresh
  async function refreshHud(switchTab = false) {
    try {
      const res = await api("/api/hud/refresh", { method: "POST" });
      $("img-hud").src = `/api/hud_image?t=${Date.now()}`;
      if (switchTab) {
        document.querySelector('.tab[data-view="hud"]').click();
      }
      lastHudRefresh = Date.now();
      updateHudUI(res.metrics);
    } catch (err) {
      showToast("HUD 刷新失败: " + err.message, true);
    }
  }
  $("btn-hud-refresh").addEventListener("click", () => refreshHud(true));
  $("chk-auto-hud").addEventListener("change", (e) => {
    clearInterval(autoHudTimer);
    if (e.target.checked) {
      refreshHud(false);
      autoHudTimer = setInterval(() => refreshHud(false), 2000);
    }
  });

  function updateHudUI(m) {
    if (!m) return;
    const pct = Math.round((m.overall_alignment_score || 0) * 100);
    const badge = $("hud-score-badge");
    badge.textContent = `HUD 对齐: ${pct}% ${m.ready ? "✅ READY" : "⚠ 需微调"}`;
    badge.className = "hud-score " + (m.ready ? "ready" : "warn");
    $("hud-label").textContent = `HUD (${m.ref_episode_uid || "-"}) · ALIGN ${pct}%`;
    const regEl = $("hud-regions");
    regEl.innerHTML = (m.regions || [])
      .map((r) => `<span><b>${r.label}</b>: ${Math.round((r.score || 0) * 100)}%</span>`)
      .join(" · ");
  }

  // Dry run single
  $("btn-dry-run").addEventListener("click", async () => {
    const dryChunks = Number($("param-dry-chunks").value || 4);
    const dryHorizon = Number($("param-dry-horizon").value || 24);
    const kVideo = Number($("param-k-video").value || 0);
    const actionSteps = Number($("param-action-steps").value || 10);
    try {
      $("btn-dry-run").disabled = true;
      showToast(`正在运行 ${dryChunks}×${dryHorizon} 步离线 Dry-Run (k=${kVideo}, 零运动)...`);
      const res = await api("/api/dry_run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cfg: Number($("param-cfg").value),
          exec_horizon: dryHorizon,
          dry_chunks: dryChunks,
          dry_horizon: dryHorizon,
          video_denoise_steps: kVideo,
          action_steps: actionSteps,
          stage: selectedStage,
          layout_tag: $("param-layout").value,
          control_tag: $("param-control").value,
        }),
      });
      lastDryResult = res.result;
      lastCompareResult = null;
      lastAblationResult = null;
      drawDryResult(lastDryResult);
      const offTag = res.result.snapshot_source === "offline_snapshot" ? " (离线快照 stage0_out)" : "";
      showToast(`Dry-Run 完成: ${res.result.total_steps || dryHorizon} 步 / ${res.result.total_duration_s || "-"}s (${res.result.latency_ms} ms)${offTag}`);
      refreshStatus();
      refreshTrials();
    } catch (err) {
      showToast("Dry-Run 失败: " + err.message, true);
    } finally {
      $("btn-dry-run").disabled = false;
    }
  });

  // Dry run multi-prompt compare
  $("btn-dry-compare").addEventListener("click", async () => {
    const dryChunks = Math.min(4, Number($("param-dry-chunks").value || 3));
    const dryHorizon = Number($("param-dry-horizon").value || 24);
    const kVideo = Number($("param-k-video").value || 0);
    const actionSteps = Number($("param-action-steps").value || 10);
    try {
      $("btn-dry-compare").disabled = true;
      showToast(`正在对比 可乐 / 玉米 / 胡萝卜 (${dryChunks}×${dryHorizon} 步, k=${kVideo})...`);
      const res = await api("/api/dry_run/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cfg: Number($("param-cfg").value),
          exec_horizon: dryHorizon,
          dry_chunks: dryChunks,
          dry_horizon: dryHorizon,
          video_denoise_steps: kVideo,
          action_steps: actionSteps,
        }),
      });
      lastCompareResult = res.result;
      lastAblationResult = null;
      drawCompareResult(lastCompareResult);
      const sep = res.result.cola_vs_corn_sep_cm;
      const offTag = res.result.snapshot_source === "offline_snapshot" ? " (离线快照 stage0_out)" : "";
      showToast("多提示对比完成" + (sep ? ` | 可乐vs玉米 L=${sep.left_cm}cm R=${sep.right_cm}cm` : "") + offTag);
      refreshStatus();
    } catch (err) {
      showToast("多提示对比失败: " + err.message, true);
    } finally {
      $("btn-dry-compare").disabled = false;
    }
  });

  // CFG Ablation (0 / 1 / 2 / 2.5)
  $("btn-dry-ablation").addEventListener("click", async () => {
    const dryChunks = Math.min(4, Number($("param-dry-chunks").value || 3));
    const dryHorizon = Number($("param-dry-horizon").value || 24);
    const kVideo = Number($("param-k-video").value || 0);
    const actionSteps = Number($("param-action-steps").value || 10);
    try {
      $("btn-dry-ablation").disabled = true;
      showToast(`正在运行 CFG 消融 (0.0 / 1.0 / 2.0 / 2.5 · ${dryChunks}×${dryHorizon} 步, k=${kVideo})...`);
      const res = await api("/api/dry_run/ablation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cfg_values: [0.0, 1.0, 2.0, 2.5],
          exec_horizon: dryHorizon,
          dry_chunks: dryChunks,
          dry_horizon: dryHorizon,
          video_denoise_steps: kVideo,
          action_steps: actionSteps,
        }),
      });
      lastAblationResult = res.result;
      lastCompareResult = null;
      drawAblationResult(lastAblationResult);
      const offTag = res.result.snapshot_source === "offline_snapshot" ? " (离线快照 stage0_out)" : "";
      showToast(`CFG 消融对比完成${offTag}`);
      refreshStatus();
    } catch (err) {
      showToast("CFG 消融失败: " + err.message, true);
    } finally {
      $("btn-dry-ablation").disabled = false;
    }
  });

  // Layout Swap Baseline & Compare
  $("btn-swap-base").addEventListener("click", async () => {
    try {
      const res = await api("/api/dry_run/swap/baseline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cfg: Number($("param-cfg").value),
          exec_horizon: Number($("param-horizon").value),
          video_denoise_steps: Number($("param-k-video").value || 0),
          action_steps: Number($("param-action-steps").value || 10),
        }),
      });
      const b = res.baseline;
      $("swap-verdict").classList.remove("hidden");
      $("swap-verdict").textContent = `📌 已记录布局 A (主导手: ${b.dominant_arm}, L=${b.chunk0.left_disp_cm}cm R=${b.chunk0.right_disp_cm}cm)。请交换桌面物体后点击「2. 对比 B」`;
      showToast("已记录布局 A 基线，请物理交换物体位置后点击对比 B");
    } catch (err) {
      showToast("记录布局 A 失败: " + err.message, true);
    }
  });

  $("btn-swap-cmp").addEventListener("click", async () => {
    try {
      const res = await api("/api/dry_run/swap/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cfg: Number($("param-cfg").value),
          exec_horizon: Number($("param-horizon").value),
          video_denoise_steps: Number($("param-k-video").value || 0),
          action_steps: Number($("param-action-steps").value || 10),
        }),
      });
      const st = res.swap_state;
      drawSwapResult(st);
      $("swap-verdict").classList.remove("hidden");
      $("swap-verdict").textContent = st.comparison.verdict;
      showToast("布局互换对比完成");
    } catch (err) {
      showToast("对比失败: " + err.message, true);
    }
  });

  // Live rollout
  $("btn-live-start").addEventListener("click", async () => {
    if (!$("chk-safety").checked) return;
    try {
      await api("/api/robot/live_start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          stage: selectedStage,
          cfg: Number($("param-cfg").value),
          exec_horizon: Number($("param-horizon").value || 10),
          adaptive_horizon: Boolean($("chk-adaptive-horizon").checked),
          pre_grasp_horizon: Number($("param-pre-horizon").value || 6),
          post_grasp_horizon: Number($("param-post-horizon").value || 14),
          video_denoise_steps: Number($("param-k-video").value || 0),
          action_steps: Number($("param-action-steps").value || 10),
          max_chunks: Number($("param-chunks").value || 0),
          speed: Number($("param-speed").value),
          deadline: Number($("param-deadline").value || 0),
          layout_tag: $("param-layout").value,
          control_tag: $("param-control").value,
          record_local_video: true,
          safety_confirmed: true,
        }),
      });
      showToast("已启动真机闭环执行（同步录屏中）！按 Esc 可随时急停");
      refreshStatus();
    } catch (err) {
      showToast("启动失败: " + err.message, true);
    }
  });

  // Render stages & prompts
  function renderStages(stages, stats) {
    const list = $("stage-list");
    list.innerHTML = (stages || [])
      .map((s) => {
        const st = (stats || {})[s.id] || { success: 0, target: s.target_trials };
        const pct = Math.min(100, Math.round(((st.success || 0) / Math.max(1, st.target)) * 100));
        const active = s.id === selectedStage ? "active" : "";
        return `
          <div class="stage-card ${active}" data-stage="${s.id}">
            <div class="stage-top">
              <span>${s.title}</span>
              <span>✅ ${st.success}/${st.target}</span>
            </div>
            <div class="stage-bar"><div class="stage-bar-fill" style="width:${pct}%"></div></div>
          </div>`;
      })
      .join("");
    list.querySelectorAll(".stage-card").forEach((el) => {
      el.addEventListener("click", () => {
        selectedStage = el.dataset.stage;
        renderStages(stages, stats);
      });
    });
    const cur = (stages || []).find((x) => x.id === selectedStage);
    if (cur) {
      $("stage-badge").textContent = selectedStage.toUpperCase();
      $("stage-guide").innerHTML = `<b>桌面检查：</b>${cur.setup}<br><b>推荐 Prompt：</b>${cur.prompt_hint}`;
    }
  }

  function renderPromptCatalog(catalog, activeMeta) {
    const activeId = activeMeta && activeMeta.kind === "episode_uid" ? activeMeta.prompt_id : null;
    const grid = $("prompt-grid");
    grid.innerHTML = (catalog || [])
      .flatMap((p) => p.uids.map((uid) => {
        const isActive = activeId === uid ? "active" : "";
        return `
          <button class="prompt-chip ${isActive}" data-uid="${uid}">
            <span class="p-name">${p.label} · ${p.tier}</span>
            <span class="p-uid">${uid}</span>
          </button>`;
      }))
      .join("");
    grid.querySelectorAll(".prompt-chip").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await api("/api/prompt/uid", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ episode_uid: btn.dataset.uid, cfg: Number($("param-cfg").value) }),
          });
          showToast(`已切换 Prompt: ${btn.dataset.uid}`);
          refreshStatus();
        } catch (err) {
          showToast("切换 Prompt 失败: " + err.message, true);
        }
      });
    });
  }

  function updateDualOutcomeBadge(outcome) {
    const b = $("dual-outcome-badge");
    if (!b) return;
    if (outcome === "success") {
      b.textContent = "✅ 已判定成功";
      b.className = "badge";
      b.style.color = "#22c55e";
    } else if (outcome === "fail") {
      b.textContent = "❌ 已判定失败";
      b.className = "badge";
      b.style.color = "#ef4444";
    } else {
      b.textContent = "⏳ 待判定";
      b.className = "badge";
      b.style.color = "#f59e0b";
    }
  }

  // Synchronized Dual / Tri-Video Replay Modal
  async function openDualModal({ title, subtitle, leftSrc, midSrc = null, right3ViewSrc, rightHeadSrc, imageOnlyUrl = null, trial = null, downloads = [] }) {
    stopDualLoop();
    dual.open = true;
    dual.trialId = trial ? trial.trial_id : null;
    const hasVideo = Boolean(leftSrc || midSrc || right3ViewSrc || rightHeadSrc);
    dual.imageOnly = Boolean(imageOnlyUrl && !hasVideo);
    dual.leftSrc = leftSrc;
    dual.midSrc = midSrc;
    dual.right3ViewSrc = right3ViewSrc;
    dual.rightHeadSrc = rightHeadSrc;
    dual.rightImageUrl = (!right3ViewSrc && !rightHeadSrc) ? imageOnlyUrl : null;
    dual.rightView = right3ViewSrc ? "3view" : "head";
    dual.progress = 0.0;
    dual.lastIdxL = -1;
    dual.lastIdxM = -1;
    dual.lastIdxR = -1;
    dual.leftInfo = null;
    dual.midInfo = null;
    dual.rightInfo = null;

    $("dual-title").textContent = title || "同步视频对比回放";
    $("dual-subtitle").textContent = subtitle || "";
    $("dual-scrubber").value = 0;

    const showLeft = Boolean(leftSrc);
    const showMid = Boolean(midSrc);
    const showRight = Boolean(right3ViewSrc || rightHeadSrc || dual.rightImageUrl);
    const visCount = (showLeft ? 1 : 0) + (showMid ? 1 : 0) + (showRight ? 1 : 0);

    $("dual-panels").classList.toggle("tri-mode", visCount === 3);
    $("dual-panels").classList.toggle("single-mode", visCount <= 1);
    $("dual-left-pane").classList.toggle("hidden", !showLeft);
    $("dual-mid-pane").classList.toggle("hidden", !showMid);
    $("dual-right-pane").classList.toggle("hidden", !showRight);
    if ($("dual-right-title")) {
      $("dual-right-title").textContent = (right3ViewSrc || rightHeadSrc) ? "③ 真机执行录像" : "③ 离线轨迹叠加图";
    }
    $("dual-view-toggle").classList.toggle("hidden", !(right3ViewSrc && rightHeadSrc));
    $("dual-transport").classList.toggle("hidden", dual.imageOnly);
    document.querySelectorAll("#dual-view-toggle .btn-chip").forEach((b) => {
      b.classList.toggle("active", b.dataset.rview === dual.rightView);
    });

    if (trial && trial.trial_id) {
      $("dual-outcome-bar").classList.remove("hidden");
      $("dual-outcome-notes").value = trial.notes || "";
      updateDualOutcomeBadge(trial.outcome || "pending");
    } else {
      $("dual-outcome-bar").classList.add("hidden");
    }

    $("dual-downloads").innerHTML = downloads
      .map((d) => `<a class="btn btn-secondary btn-xs" href="${d.href}" download>${d.label}</a>`)
      .join("");

    $("dual-modal").classList.remove("hidden");

    if (dual.rightImageUrl) {
      $("dual-right-stat").textContent = "Dry-Run 轨迹叠加图";
      $("dual-right-img").src = dual.rightImageUrl;
    }
    if (dual.imageOnly) {
      return;
    }

    const rSrc = activeRightSrc();
    try {
      const [lInfo, mInfo, rInfo] = await Promise.all([
        leftSrc ? api(`/api/video/info?src=${encodeURIComponent(leftSrc)}`) : Promise.resolve(null),
        midSrc ? api(`/api/video/info?src=${encodeURIComponent(midSrc)}`) : Promise.resolve(null),
        rSrc ? api(`/api/video/info?src=${encodeURIComponent(rSrc)}`) : Promise.resolve(null),
      ]);
      dual.leftInfo = lInfo;
      dual.midInfo = mInfo;
      dual.rightInfo = rInfo;
      renderDualFrame(true);
      startDualLoop();
    } catch (err) {
      showToast("加载视频信息失败: " + err.message, true);
    }
  }

  async function submitModalOutcome(outcome) {
    if (!dual.trialId) return;
    const notes = ($("dual-outcome-notes").value || "").trim();
    try {
      await api(`/api/trials/${encodeURIComponent(dual.trialId)}/label`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ outcome, notes }),
      });
      updateDualOutcomeBadge(outcome);
      showToast(`已记录 ${dual.trialId}: ${outcome === "success" ? "✅ 成功" : "❌ 失败"}${notes ? " (" + notes + ")" : ""}`);
      refreshTrials();
      refreshStatus();
    } catch (err) {
      showToast("保存结果失败: " + err.message, true);
    }
  }

  $("dual-btn-pass").addEventListener("click", () => submitModalOutcome("success"));
  $("dual-btn-fail").addEventListener("click", () => submitModalOutcome("fail"));
  document.querySelectorAll("#dual-quick-tags [data-qnote]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const inp = $("dual-outcome-notes");
      const cur = (inp.value || "").trim();
      const tag = btn.dataset.qnote;
      inp.value = cur ? (cur.includes(tag) ? cur : `${cur}; ${tag}`) : tag;
    });
  });

  function activeRightSrc() {
    if (dual.rightView === "head" && dual.rightHeadSrc) return dual.rightHeadSrc;
    return dual.right3ViewSrc || dual.rightHeadSrc;
  }

  function closeDualModal() {
    stopDualLoop();
    dual.open = false;
    $("dual-modal").classList.add("hidden");
  }
  $("dual-close").addEventListener("click", closeDualModal);

  document.querySelectorAll("#dual-view-toggle .btn-chip").forEach((btn) => {
    btn.addEventListener("click", async () => {
      dual.rightView = btn.dataset.rview;
      document.querySelectorAll("#dual-view-toggle .btn-chip").forEach((b) => {
        b.classList.toggle("active", b.dataset.rview === dual.rightView);
      });
      const rSrc = activeRightSrc();
      if (rSrc) {
        dual.rightInfo = await api(`/api/video/info?src=${encodeURIComponent(rSrc)}`);
        dual.lastIdxR = -1;
        renderDualFrame(true);
      }
    });
  });

  $("dual-play").addEventListener("click", () => {
    if (dual.playing) {
      stopDualLoop();
    } else {
      startDualLoop();
    }
  });
  $("dual-sync-mode").addEventListener("change", (e) => {
    dual.syncMode = e.target.value;
    dual.progress = 0.0;
    $("dual-scrubber").value = 0;
    renderDualFrame(true);
  });
  $("dual-speed").addEventListener("change", (e) => {
    dual.speed = Number(e.target.value || 1.0);
  });
  $("dual-scrubber").addEventListener("input", (e) => {
    const frac = Number(e.target.value) / 1000.0;
    if (dual.syncMode === "progress") {
      dual.progress = frac;
    } else {
      const maxDur = Math.max(
        dual.leftInfo ? dual.leftInfo.duration_s : 0,
        dual.midInfo ? dual.midInfo.duration_s : 0,
        dual.rightInfo ? dual.rightInfo.duration_s : 0,
        0.1
      );
      dual.progress = frac * maxDur;
    }
    renderDualFrame(true);
  });

  function startDualLoop() {
    clearInterval(dual.timer);
    dual.playing = true;
    dual.lastTick = performance.now();
    $("dual-play").textContent = "⏸ 暂停";
    dual.timer = setInterval(() => {
      const now = performance.now();
      const dt = ((now - dual.lastTick) / 1000.0) * dual.speed;
      dual.lastTick = now;
      const maxDur = Math.max(
        dual.leftInfo ? dual.leftInfo.duration_s : 0,
        dual.midInfo ? dual.midInfo.duration_s : 0,
        dual.rightInfo ? dual.rightInfo.duration_s : 0,
        0.5
      );
      if (dual.syncMode === "progress") {
        dual.progress = (dual.progress + dt / maxDur) % 1.0;
        $("dual-scrubber").value = Math.round(dual.progress * 1000);
      } else {
        dual.progress = (dual.progress + dt) % maxDur;
        $("dual-scrubber").value = Math.round((dual.progress / maxDur) * 1000);
      }
      renderDualFrame(false);
    }, 66); // ~15 fps smooth sync
  }

  function stopDualLoop() {
    clearInterval(dual.timer);
    dual.timer = null;
    dual.playing = false;
    $("dual-play").textContent = "▶ 播放";
  }

  function computeIdx(info) {
    if (!info) return 0;
    if (dual.syncMode === "progress") {
      return Math.min(info.frames - 1, Math.max(0, Math.round(dual.progress * (info.frames - 1))));
    }
    const idx = Math.floor(dual.progress * info.fps);
    return Math.min(info.frames - 1, Math.max(0, idx));
  }

  function renderDualFrame(force) {
    if (dual.leftInfo && dual.leftSrc) {
      const idxL = computeIdx(dual.leftInfo);
      const tL = (idxL / dual.leftInfo.fps).toFixed(1);
      $("dual-left-stat").textContent = `${tL}s / ${dual.leftInfo.duration_s.toFixed(1)}s (f${idxL + 1}/${dual.leftInfo.frames})`;
      if ((force || idxL !== dual.lastIdxL) && !dual.busyL) {
        dual.busyL = true;
        dual.lastIdxL = idxL;
        const imgL = $("dual-left-img");
        imgL.onload = imgL.onerror = () => { dual.busyL = false; };
        imgL.src = `/api/video/frame?src=${encodeURIComponent(dual.leftSrc)}&idx=${idxL}&w=640`;
      }
    }
    if (dual.midInfo && dual.midSrc) {
      const idxM = computeIdx(dual.midInfo);
      const tM = (idxM / dual.midInfo.fps).toFixed(1);
      $("dual-mid-stat").textContent = `${tM}s / ${dual.midInfo.duration_s.toFixed(1)}s (f${idxM + 1}/${dual.midInfo.frames})`;
      if ((force || idxM !== dual.lastIdxM) && !dual.busyM) {
        dual.busyM = true;
        dual.lastIdxM = idxM;
        const imgM = $("dual-mid-img");
        imgM.onload = imgM.onerror = () => { dual.busyM = false; };
        imgM.src = `/api/video/frame?src=${encodeURIComponent(dual.midSrc)}&idx=${idxM}&w=640`;
      }
    }
    const rSrc = activeRightSrc();
    if (dual.rightInfo && rSrc) {
      const idxR = computeIdx(dual.rightInfo);
      const tR = (idxR / dual.rightInfo.fps).toFixed(1);
      $("dual-right-stat").textContent = `${tR}s / ${dual.rightInfo.duration_s.toFixed(1)}s (f${idxR + 1}/${dual.rightInfo.frames})`;
      if ((force || idxR !== dual.lastIdxR) && !dual.busyR) {
        dual.busyR = true;
        dual.lastIdxR = idxR;
        const imgR = $("dual-right-img");
        imgR.onload = imgR.onerror = () => { dual.busyR = false; };
        imgR.src = `/api/video/frame?src=${encodeURIComponent(rSrc)}&idx=${idxR}&w=640`;
      }
    }
  }

  document.querySelectorAll("#trial-filters [data-tfilter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      trialFilter = btn.dataset.tfilter;
      document.querySelectorAll("#trial-filters [data-tfilter]").forEach((b) => {
        b.classList.toggle("active", b.dataset.tfilter === trialFilter);
      });
      refreshTrials();
    });
  });

  function openTrialReplayModal(t) {
    if (!t) return;
    const leftRel = t.prompt_video_url ? t.prompt_video_url.replace(/^\//, "") : null;
    const midRel = t.model_video_url ? t.model_video_url.replace(/^\//, "") : null;
    const r3 = t.local_3view_url ? t.local_3view_url.replace(/^\//, "") : null;
    const rHead = t.local_head_url ? t.local_head_url.replace(/^\//, "") : null;
    const downloads = [];
    if (t.local_3panel_url) downloads.push({ label: "⬇ 3视频合成 MP4", href: t.local_3panel_url });
    if (t.local_sbs_url) downloads.push({ label: "⬇ 双屏合成 MP4", href: t.local_sbs_url });
    if (t.model_video_url) downloads.push({ label: "⬇ 模型想象视频 MP4", href: t.model_video_url });
    if (t.local_3view_url) downloads.push({ label: "⬇ 真机 3 视角 MP4", href: t.local_3view_url });
    if (t.local_head_url) downloads.push({ label: "⬇ 原始头视角 MP4", href: t.local_head_url });
    if (t.prompt_video_url) downloads.push({ label: "⬇ Prompt 视频 MP4", href: t.prompt_video_url });
    if (t.dry_overlay_url) downloads.push({ label: "⬇ 轨迹叠加图 JPG", href: t.dry_overlay_url });

    const kVal = t.video_denoise_steps != null ? t.video_denoise_steps : 0;
    const actVal = t.action_steps != null ? t.action_steps : "-";
    const titleStr = t.trial_id
      ? `${t.trial_id} · ${(t.stage || "").toUpperCase()} (${t.outcome || "pending"})`
      : `离线 Dry-Run 对比 · ${t.prompt_id || t.prompt || "-"}`;
    openDualModal({
      title: titleStr,
      subtitle: `Prompt: ${t.prompt_id || t.prompt || "-"} | cfg=${t.cfg} | k=${kVal} | action_steps=${actVal} | layout=${t.layout_tag || "normal"}`,
      leftSrc: leftRel,
      midSrc: midRel,
      right3ViewSrc: r3,
      rightHeadSrc: rHead,
      imageOnlyUrl: t.dry_overlay_url || null,
      trial: t.trial_id ? t : null,
      downloads,
    });
  }

  function formatMB(bytes, mb) {
    const value = mb ?? (bytes == null ? null : bytes / (1024 * 1024));
    if (value == null) return "—";
    return value > 0 && value < 0.1 ? "<0.1MB" : Number(value).toFixed(1) + "MB";
  }

  async function refreshStorageStats() {
    const el = $("storage-stats-text");
    try {
      const res = await api("/api/storage/stats");
      const s = res.storage ?? res;
      const trials = s.trials;
      const videos = s.rollout_videos;
      const cache = s.prompt_cache;
      const temp = s.runtime_temp;
      const archives = s.archives;
      const cacheSize = formatMB(cache.bytes, cache.mb);
      const orphanCount = videos.orphan_dirs;
      const junkCount = orphanCount + temp.files;
      const freeGB = s.disk_free_gb;
      el.textContent = [
        `共 ${trials.total} 条（真机 ${trials.live} · Dry ${trials.dry_run}）`,
        `录像 ${formatMB(videos.bytes, videos.mb)}`,
        `Prompt 缓存 ${cache.files} 个 / ${cacheSize}`,
        `孤儿录像 ${orphanCount} 个 / ${formatMB(videos.orphan_bytes, videos.orphan_mb)}`,
        `临时文件 ${temp.files} 个 / ${formatMB(temp.bytes, temp.mb)}`,
        `归档 ${archives.files} 份 / ${formatMB(archives.bytes, archives.mb)}`,
        `磁盘可用 ${Number.isFinite(freeGB) ? freeGB.toFixed(1) + "GB" : "—"}`,
        `Dry自动上限 ${trials.max_dry_run_keep}条`,
      ].join(" · ");
      $("btn-cleanup-cache").textContent = `♻ 清Prompt缓存 (${cacheSize})`;
      $("btn-cleanup-junk").textContent = "🧼 清临时/孤儿" + (junkCount > 0 ? ` (${junkCount})` : "");
      $("btn-cleanup-archives").textContent = "📦 清备份归档" + (archives.files > 0 ? ` (${archives.files})` : "");
    } catch (err) {
      el.textContent = "存储统计读取失败：" + err.message;
      $("btn-cleanup-cache").textContent = "♻ 清Prompt缓存";
      $("btn-cleanup-junk").textContent = "🧼 清临时/孤儿";
      $("btn-cleanup-archives").textContent = "📦 清备份归档";
    }
  }

  async function runStorageAction(btn, warning, url, body, onSuccess) {
    if (!confirm(warning)) return;
    btn.disabled = true;
    try {
      const result = await api(url, body ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      } : { method: "DELETE" });
      if (onSuccess) onSuccess();
      const freed = formatMB(result.total_freed_bytes ?? result.freed_bytes);
      let label = "已删除 1 条记录";
      if (body?.scope) {
        label = `记录清除完成（${result.removed_count} 条记录）`;
      } else if (body?.actions && result.details) {
        const count = Object.values(result.details).reduce(
          (sum, item) => sum + (item.dirs ?? item.files ?? (item.reset ? 1 : 0)), 0
        );
        label = `清理完成（${count} 项）`;
      }
      showToast(freed === "—" ? label : `${label}，释放 ${freed}`);
      await Promise.all([refreshTrials(), refreshStatus()]);
    } catch (err) {
      showToast("操作失败：" + err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  function bindTrialClear(id, scope, target) {
    const btn = $(id);
    const warning = (scope === "all" ? "⚠️ 警告：此操作涉及所有实验类型！\n" : "") +
      `确认清除${target}？正在运行的实验会保留。\n记录将备份到 .jsonl 归档，关联的 Rollout 录像将永久删除，无法从归档恢复。`;
    btn.addEventListener("click", () => runStorageAction(btn, warning, "/api/trials/clear", {
      scope, delete_files: true, archive: true,
    }));
  }

  bindTrialClear("btn-clear-dry", "dry_only", "所有 Dry-Run 记录");
  bindTrialClear("btn-clear-pending", "pending", "所有待判定记录（包括真机实验）");
  bindTrialClear("btn-clear-all", "all", "全部非运行中的实验记录及关联录像");

  function bindCleanup(id, warning, actions, onSuccess) {
    const btn = $(id);
    btn.addEventListener("click", () => runStorageAction(btn, warning, "/api/storage/cleanup", { actions }, onSuccess));
  }

  bindCleanup("btn-cleanup-junk", "确认删除无记录关联的录像、运行临时文件和布局交换对比状态？",
    ["orphan_rollouts", "runtime_temp", "swap_state"], () => {
      $("swap-verdict").textContent = "";
      $("swap-verdict").classList.add("hidden");
    });
  bindCleanup("btn-cleanup-cache", "确认清除 Prompt 视频缓存？下次使用时将重新获取。", ["prompt_cache"], () => {
    Object.keys(promptVideoCacheByUid).forEach((uid) => delete promptVideoCacheByUid[uid]);
  });
  bindCleanup("btn-cleanup-archives", "确认永久删除全部 .jsonl 备份归档？删除后无法恢复。", ["archives"]);

  async function refreshTrials() {
    refreshStorageStats();
    try {
      const res = await api("/api/trials?limit=60");
      const el = $("trials-list");
      const allRows = res.trials || [];
      const rows = allRows.filter((t) => {
        if (trialFilter === "live") return t.mode === "live" || t.mode === "manual_video";
        if (trialFilter === "pending") return (t.outcome || "pending") === "pending";
        if (trialFilter === "success") return t.outcome === "success";
        if (trialFilter === "fail") return t.outcome === "fail";
        return true;
      });
      if (!rows.length) {
        el.innerHTML = `<div class="muted">当前筛选下暂无实验记录。</div>`;
        return;
      }
      el.innerHTML = rows
        .map((t, i) => {
          const badge = t.mode === "live" ? "🚀 LIVE" : (t.mode === "manual_video" ? "🎥 MANUAL" : "🧪 DRY");
          const out = t.outcome || "pending";
          const outTag = out === "success" ? "✅ 成功" : out === "fail" ? "❌ 失败" : "⏳ 待判定";
          const tags = [t.layout_tag, t.control_tag].filter((x) => x && x !== "normal" && x !== "guided").join("·");
          const hasVideo = Boolean(t.local_3view_url || t.local_head_url);
          const kVal = t.video_denoise_steps != null ? t.video_denoise_steps : 0;
          let vidBadge = "";
          if (t.local_3panel_url || (t.model_video_url && hasVideo)) {
            vidBadge = `<span class="vid-badge">🧠 3视频对比</span>`;
          } else if (t.local_sbs_url) {
            vidBadge = `<span class="vid-badge">🎥 3视角+双屏</span>`;
          } else if (hasVideo) {
            vidBadge = `<span class="vid-badge">🎥 3视角</span>`;
          } else if (t.model_video_url && t.dry_overlay_url) {
            vidBadge = `<span class="vid-badge">🧠 模型视频+轨迹图</span>`;
          } else if (t.model_video_url) {
            vidBadge = `<span class="vid-badge">🧠 模型想象视频</span>`;
          } else if (t.dry_overlay_url) {
            vidBadge = `<span class="vid-badge">🖼 轨迹图</span>`;
          }

          const replayBtn = (hasVideo || t.model_video_url)
            ? `<button class="btn btn-primary btn-xs" data-replay="${i}">🎬 ${t.model_video_url ? "3视频回放" : "回放并判定"}</button>`
            : (t.dry_overlay_url
              ? `<button class="btn btn-secondary btn-xs" data-replay="${i}">🖼 轨迹图 &amp; 判定</button>`
              : (t.prompt_video_url ? `<button class="btn btn-secondary btn-xs" data-replay="${i}">▶ Prompt视频</button>` : ""));
          return `
            <div class="trial-item outcome-${out}">
              <div class="trial-top">
                <span>${outTag} · ${badge} · ${(t.stage || "").toUpperCase()} ${tags ? `[${tags}]` : ""}</span>
                <span class="muted">${t.timestamp}</span>
              </div>
              <div class="trial-meta">
                <b>Prompt:</b> <code>${t.prompt_id || t.prompt || "-"}</code> · cfg=${t.cfg} · k=${kVal}
                ${t.chunks_executed != null ? `· ${t.chunks_executed} chunks` : ""}
                ${vidBadge}
              </div>
              <div class="trial-actions">
                ${replayBtn}
                <button class="btn btn-pass btn-xs" data-lbl="${t.trial_id}" data-out="success">✅ 成功</button>
                <button class="btn btn-fail btn-xs" data-lbl="${t.trial_id}" data-out="fail">❌ 失败</button>
                <span class="muted">${t.notes || t.stop_reason || ""}</span>
                <button class="btn btn-danger-ghost btn-xs btn-del-trial" data-del-trial="${t.trial_id}" title="删除此条记录与关联视频">🗑</button>
              </div>
            </div>`;
        })
        .join("");

      el.querySelectorAll("[data-replay]").forEach((b) => {
        b.addEventListener("click", () => openTrialReplayModal(rows[Number(b.dataset.replay)]));
      });

      el.querySelectorAll("[data-del-trial]").forEach((btn) => {
        const tid = btn.dataset.delTrial;
        btn.addEventListener("click", () => runStorageAction(btn,
          `确认永久删除实验记录 ${tid} 及其关联视频？`, `/api/trials/${encodeURIComponent(tid)}`));
      });

      el.querySelectorAll("[data-lbl]").forEach((b) => {
        b.addEventListener("click", async () => {
          await api(`/api/trials/${encodeURIComponent(b.dataset.lbl)}/label`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ outcome: b.dataset.out }),
          });
          refreshTrials();
          refreshStatus();
        });
      });
    } catch (_) {}
  }

  // Trajectory Canvas View Toggle & Calibration Chip
  function updateCalibChip(c) {
    const chip = $("calib-source-chip");
    if (!chip || !c) return;
    const labels = {
      robot_ros_service: "本机出厂 (ROS)",
      cached_robot: "本机缓存",
      override_file: "自定义覆盖",
      default_pnp0827: "默认 (pnp_0827)",
    };
    const srcLabel = labels[c.source] || c.source || "默认";
    chip.textContent = `🎯 内参: ${srcLabel}`;
    chip.classList.toggle("active", c.source === "robot_ros_service" || c.source === "cached_robot");
    chip.title = `source=${c.source} | fx=${Number(c.fx).toFixed(2)}, fy=${Number(c.fy).toFixed(2)}, cx=${Number(c.cx).toFixed(2)}, cy=${Number(c.cy).toFixed(2)}${c.fetched_at ? " | synced=" + c.fetched_at : ""}（点击重新同步本机 ROS 内参）`;
  }

  $("calib-source-chip").addEventListener("click", async () => {
    try {
      const res = await api("/api/calib/refresh", { method: "POST" });
      const c = res.camera_calib;
      updateCalibChip(c);
      showToast(
        `相机内参已刷新: ${c.source} (fx=${Number(c.fx).toFixed(1)}, fy=${Number(c.fy).toFixed(1)}, cx=${Number(c.cx).toFixed(1)}, cy=${Number(c.cy).toFixed(1)})`
      );
      refreshStatus();
    } catch (err) {
      showToast("内参刷新失败: " + err.message, true);
    }
  });

  document.querySelectorAll("[data-traj-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      trajViewMode = btn.dataset.trajView;
      document.querySelectorAll("[data-traj-view]").forEach((b) => {
        b.classList.toggle("active", b.dataset.trajView === trajViewMode);
      });
      $("xy-canvas-title").textContent =
        trajViewMode === "image"
          ? "初始头相机轨迹叠加 (3D→2D · 指尖 TCP)"
          : "俯视桌面 XY 轨迹 (米 · S1 基坐标系)";
      redrawCurrentPlot();
    });
  });

  function drawPillLabel(ctx, text, x, y, textColor, W, H) {
    ctx.font = "bold 11px sans-serif";
    const tw = ctx.measureText(text).width;
    const bw = tw + 10;
    const bh = 18;
    const bx = Math.max(4, Math.min(W - bw - 4, x));
    const by = Math.max(4, Math.min(H - bh - 4, y));
    ctx.fillStyle = "rgba(11, 16, 24, 0.86)";
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 4);
    else ctx.rect(bx, by, bw, bh);
    ctx.fill();
    ctx.strokeStyle = textColor;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = textColor;
    ctx.fillText(text, bx + 5, by + 13);
  }

  function drawHaloArrow(ctx, ptsPx, color, width, dashed, tag, W, H, noArrow = false) {
    if (!ptsPx || ptsPx.length < 2) return;
    const lw = width || 3.2;

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (dashed) ctx.setLineDash([6, 4]);

    // Dark outline halo for high contrast on both bright mat and dark props
    ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
    ctx.lineWidth = lw + 3.5;
    ctx.beginPath();
    ptsPx.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
    ctx.stroke();

    // Main colored line
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    ptsPx.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
    ctx.stroke();
    ctx.setLineDash([]);

    // Step dots every 6 frames
    for (let i = 0; i < ptsPx.length - 1; i += 6) {
      const [px, py] = ptsPx[i];
      ctx.fillStyle = "rgba(0, 0, 0, 0.85)";
      ctx.beginPath();
      ctx.arc(px, py, 3.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, py, 1.9, 0, Math.PI * 2);
      ctx.fill();
    }

    const endPt = ptsPx[ptsPx.length - 1];
    if (!noArrow) {
      // Endpoint arrowhead (walk backward if final step < 2px)
      let prevPt = ptsPx[ptsPx.length - 2];
      for (let j = ptsPx.length - 2; j >= 0; j--) {
        const dx = endPt[0] - ptsPx[j][0];
        const dy = endPt[1] - ptsPx[j][1];
        if (Math.hypot(dx, dy) >= 2.0) {
          prevPt = ptsPx[j];
          break;
        }
      }
      const ang = Math.atan2(endPt[1] - prevPt[1], endPt[0] - prevPt[0]);
      const headLen = 10;
      const spread = 0.52;
      ctx.beginPath();
      ctx.moveTo(endPt[0], endPt[1]);
      ctx.lineTo(endPt[0] - headLen * Math.cos(ang - spread), endPt[1] - headLen * Math.sin(ang - spread));
      ctx.lineTo(endPt[0] - headLen * Math.cos(ang + spread), endPt[1] - headLen * Math.sin(ang + spread));
      ctx.closePath();
      ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.restore();

    if (tag) {
      drawPillLabel(ctx, tag, endPt[0] + 7, endPt[1] - 12, color, W, H);
    }
  }

  function drawImageOverlayPlot(paths, initLeftUv, initRightUv) {
    const canvas = $("canvas-xy");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0b1018";
    ctx.fillRect(0, 0, W, H);

    if (trajBgLoaded && trajBgImg.naturalWidth > 0) {
      ctx.drawImage(trajBgImg, 0, 0, W, H);
      ctx.fillStyle = "rgba(6, 10, 18, 0.16)";
      ctx.fillRect(0, 0, W, H);
    } else {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("等待初始头相机图像（离线可点右侧 Dry-Run 加载缓存快照）", W / 2, H / 2);
      ctx.textAlign = "left";
    }

    const sx = W / 1280.0;
    const sy = H / 720.0;

    const drawStartMarker = (uv, col, lbl) => {
      if (!uv || uv.length < 2) return;
      const px = uv[0] * sx;
      const py = uv[1] * sy;
      ctx.fillStyle = "rgba(0, 0, 0, 0.85)";
      ctx.beginPath();
      ctx.arc(px, py, 7.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, Math.PI * 2);
      ctx.fill();
      drawPillLabel(ctx, lbl, px + 9, py - 9, col, W, H);
    };

    (paths || []).forEach((p) => {
      if (!p.uvs || !p.uvs.length) return;
      const ptsPx = p.uvs
        .filter((uv) => uv && uv.length >= 2)
        .map((uv) => [uv[0] * sx, uv[1] * sy]);
      if (ptsPx.length >= 2) {
        drawHaloArrow(ctx, ptsPx, p.color, p.width || 3.2, p.dashed, p.tag, W, H, Boolean(p.noArrow));
      }
    });

    drawStartMarker(initLeftUv, "#38bdf8", "L0");
    drawStartMarker(initRightUv, "#f59e0b", "R0");

    if (!paths || !paths.length) {
      drawPillLabel(
        ctx,
        "点击右侧 🧪 离线 Dry-Run / 📊 多提示对比，即可在此初始图上直接绘制预测轨迹",
        16,
        H - 26,
        "#e2e8f0",
        W,
        H
      );
    }
  }

  function renderTrajPlot(plotState) {
    if (!plotState) return;
    lastPlotState = plotState;
    if (plotState.bgTs && plotState.bgTs !== trajBgTs) {
      loadTrajBg(plotState.bgTs);
    }
    const hasUvs =
      (plotState.paths || []).some((p) => p.uvs && p.uvs.length >= 2) ||
      Boolean(plotState.initLeftUv) ||
      Boolean(plotState.initRightUv);

    if (trajViewMode === "image" && (hasUvs || !(plotState.paths || []).length)) {
      drawImageOverlayPlot(plotState.paths || [], plotState.initLeftUv, plotState.initRightUv);
    } else {
      drawXYPlot(plotState.paths || [], plotState.initLeftXyz, plotState.initRightXyz);
    }
  }

  function redrawCurrentPlot() {
    if (lastPlotState) {
      renderTrajPlot(lastPlotState);
    } else if (trajViewMode === "image") {
      drawImageOverlayPlot([], null, null);
    } else {
      drawXYPlot([], null, null);
    }
  }

  // Canvas Plotting (Top-down XY Grid)
  function drawXYPlot(paths, initLeft, initRight) {
    const canvas = $("canvas-xy");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0b1018";
    ctx.fillRect(0, 0, W, H);

    const yMin = -0.38, yMax = 0.38;
    const xMin = 0.22, xMax = 0.62;
    const pad = 28;
    const toPx = (x, y) => [
      pad + ((yMax - y) / (yMax - yMin)) * (W - 2 * pad),
      H - pad - ((x - xMin) / (xMax - xMin)) * (H - 2 * pad),
    ];

    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let x = 0.25; x <= 0.60; x += 0.05) {
      const [, py] = toPx(x, 0);
      ctx.beginPath(); ctx.moveTo(pad, py); ctx.lineTo(W - pad, py); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.font = "10px monospace";
      ctx.fillText(`x=${x.toFixed(2)}`, 4, py + 3);
    }
    for (let y = -0.3; y <= 0.31; y += 0.1) {
      const [px] = toPx(0.3, y);
      ctx.beginPath(); ctx.moveTo(px, pad); ctx.lineTo(px, H - pad); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.font = "10px monospace";
      ctx.fillText(`${y.toFixed(1)}`, px - 10, H - 8);
    }

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.fillText("← 左臂 (+Y)", pad, 16);
    ctx.fillText("前方 (+X)", W / 2 - 22, 16);
    ctx.fillText("右臂 (-Y) →", W - pad - 64, 16);

    const drawMarker = (pt, col, lbl) => {
      if (!pt) return;
      const [px, py] = toPx(pt[0], pt[1]);
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillText(lbl, px + 6, py + 3);
    };
    drawMarker(initLeft, "#38bdf8", "L0");
    drawMarker(initRight, "#f59e0b", "R0");

    paths.forEach((p) => {
      if (!p.pts || p.pts.length < 2) return;
      ctx.strokeStyle = p.color;
      ctx.lineWidth = p.width || 2.5;
      if (p.dashed) ctx.setLineDash([5, 4]);
      else ctx.setLineDash([]);
      ctx.beginPath();
      p.pts.forEach((pt, i) => {
        const [px, py] = toPx(pt[0], pt[1]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      const [ex, ey] = toPx(p.pts[p.pts.length - 1][0], p.pts[p.pts.length - 1][1]);
      if (!p.noArrow) {
        ctx.fillStyle = p.color;
        ctx.beginPath(); ctx.arc(ex, ey, 4, 0, Math.PI * 2); ctx.fill();
      }
      if (p.tag) {
        ctx.font = "10.5px sans-serif";
        ctx.fillText(p.tag, ex + 6, ey - 4);
      }
    });
  }

  function splitChunkSeries(xyz, uvs, color, tag, c0Steps) {
    const n = (xyz || []).length;
    if (c0Steps && c0Steps >= 2 && c0Steps < n) {
      return [
        {
          pts: xyz.slice(0, c0Steps),
          uvs: uvs ? uvs.slice(0, c0Steps) : null,
          color,
          width: 3.4,
          dashed: false,
          noArrow: true,
        },
        {
          pts: xyz.slice(c0Steps - 1),
          uvs: uvs ? uvs.slice(c0Steps - 1) : null,
          color,
          width: 2.6,
          dashed: true,
          tag,
        },
      ];
    }
    return [{ pts: xyz, uvs, color, tag }];
  }

  function drawZGPlot(chunk, chunk0Steps = 0) {
    const canvas = $("canvas-zg");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0b1018";
    ctx.fillRect(0, 0, W, H);

    const n = (chunk.left_xyz || []).length;
    if (!n) return;
    const pad = 34;
    const midY = H / 2;
    const zs = [...chunk.left_xyz.map((p) => p[2]), ...chunk.right_xyz.map((p) => p[2])];
    const zMin = Math.min(0.76, Math.min(...zs) - 0.02);
    const zMax = Math.max(0.98, Math.max(...zs) + 0.02);
    const toX = (i) => pad + (i / Math.max(1, n - 1)) * (W - 2 * pad);
    const toZ = (z) => (midY - 14) - ((z - zMin) / Math.max(1e-4, zMax - zMin)) * (midY - pad - 14);
    const toG = (g) => (H - pad) - (Math.max(0, Math.min(100, g)) / 100) * (H - midY - pad - 10);

    ctx.strokeStyle = "#1e293b";
    ctx.beginPath(); ctx.moveTo(pad, midY); ctx.lineTo(W - pad, midY); ctx.stroke();

    if (chunk0Steps > 0 && chunk0Steps < n) {
      const cx = toX(chunk0Steps - 1);
      ctx.save();
      ctx.strokeStyle = "#475569";
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(cx, pad - 10); ctx.lineTo(cx, H - pad + 4); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#94a3b8"; ctx.font = "10px monospace";
      ctx.fillText("Chunk0 | 开环外推", Math.min(W - 110, cx + 4), midY - 4);
    }

    ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px monospace";
    ctx.fillText(`Z Height (${zMin.toFixed(2)} - ${zMax.toFixed(2)} m)`, pad, 16);
    ctx.fillText("Gripper (0 open - 100 closed)", pad, midY + 14);
    ctx.fillText("0s", pad - 4, H - 10);
    ctx.fillText(`${(n / 30.0).toFixed(1)}s (${n}f)`, W - pad - 46, H - 10);

    const plotLine = (vals, mapY, col) => {
      ctx.strokeStyle = col; ctx.lineWidth = 2.2;
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = toX(i), y = mapY(v);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    plotLine(chunk.left_xyz.map((p) => p[2]), toZ, "#38bdf8");
    plotLine(chunk.right_xyz.map((p) => p[2]), toZ, "#f59e0b");
    plotLine(chunk.left_gripper, toG, "#38bdf8");
    plotLine(chunk.right_gripper, toG, "#f59e0b");

    ctx.fillStyle = "#38bdf8"; ctx.fillText("— 左臂/左爪", W - 160, 16);
    ctx.fillStyle = "#f59e0b"; ctx.fillText("— 右臂/右爪", W - 82, 16);
  }

  function drawDryResult(res) {
    if (!res || !res.chunk0) return;
    const full = res.full || res.chunk0;
    const c0 = res.chunk0;
    const c0Steps = c0.steps || (c0.left_xyz || []).length;
    const totSteps = res.total_steps || full.steps || (full.left_xyz || []).length;
    const totDur = res.total_duration_s != null ? res.total_duration_s : (totSteps / 30.0).toFixed(1);
    const titleEl = $("traj-card-title");
    if (titleEl) {
      titleEl.textContent = `离线 Dry-Run / ICL 消融 / 实时轨迹可视化 (${totSteps} 步 · ${totDur}s · 30 Hz)`;
    }
    const offTag = res.snapshot_source === "offline_snapshot" ? `<span class="metric-chip" style="border-color:#f59e0b;color:#f59e0b">离线快照</span>` : "";
    const kVal = res.video_denoise_steps != null ? res.video_denoise_steps : 0;
    const metrics = $("traj-metrics");
    metrics.innerHTML = `
      ${offTag}
      <span class="metric-chip">${totSteps}步/${totDur}s</span>
      <span class="metric-chip">k=${kVal}</span>
      <span class="metric-chip">locked=${res.locked_max_delta}</span>
      <span class="metric-chip">jump=${res.max_step_jump_cm}cm</span>
      <span class="metric-chip">lat=${res.latency_ms}ms</span>
      <span class="metric-chip">L Δ=${JSON.stringify(full.left_delta_cm)}cm</span>
      <span class="metric-chip">R Δ=${JSON.stringify(full.right_delta_cm)}cm</span>
    `;
    if (res.model_video_url || res.prompt_video_url || res.dry_overlay_url) {
      const replay = document.createElement("button");
      replay.className = "btn btn-primary btn-xs";
      replay.textContent = res.model_video_url ? "🎬 观看3视频对比 (Prompt / 模型想象 / 轨迹)" : "🎬 查看轨迹叠加与 Prompt";
      replay.addEventListener("click", () => openTrialReplayModal(res));
      metrics.appendChild(replay);
    }
    const paths = [
      ...splitChunkSeries(full.left_xyz, full.left_uv, "#38bdf8", `L ${totDur}s`, c0Steps),
      ...splitChunkSeries(full.right_xyz, full.right_uv, "#f59e0b", `R ${totDur}s`, c0Steps),
    ];
    renderTrajPlot({
      bgTs: res.bg_ts,
      initLeftXyz: full.init_left_xyz,
      initRightXyz: full.init_right_xyz,
      initLeftUv: full.init_left_uv,
      initRightUv: full.init_right_uv,
      paths,
    });
    drawZGPlot(full, c0Steps);
    $("traj-legend").textContent =
      totSteps > c0Steps
        ? `实线 = Chunk 0 精确预测 (0-${(c0Steps / 30.0).toFixed(2)}s)，虚线 = 自回归开环外推 (${(c0Steps / 30.0).toFixed(2)}-${totDur}s，静态初始画面)。`
        : `实线 = 精确预测 (${totSteps} 步 / ${totDur}s)，指尖 TCP 3D→2D 标定投影绘制。`;
  }

  function drawCompareResult(res) {
    if (!res || !res.series || !res.series.length) return;
    const first = res.series[0];
    const sep = res.cola_vs_corn_sep_cm;
    const totSteps = first.total_steps || first.steps || (first.left_xyz || []).length;
    const totDur = first.total_duration_s != null ? first.total_duration_s : (totSteps / 30.0).toFixed(1);
    const titleEl = $("traj-card-title");
    if (titleEl) {
      titleEl.textContent = `离线 Dry-Run / ICL 消融 / 实时轨迹可视化 (${totSteps} 步 · ${totDur}s · 30 Hz)`;
    }
    const offTag = res.snapshot_source === "offline_snapshot" ? `<span class="metric-chip" style="border-color:#f59e0b;color:#f59e0b">离线快照</span>` : "";
    $("traj-metrics").innerHTML = offTag + res.series
      .map((s) => `<span class="metric-chip" style="border-color:${s.color}">${s.label}: LΔx=${s.left_delta_cm[0]} RΔx=${s.right_delta_cm[0]}</span>`)
      .join("") + (sep ? `<span class="metric-chip">可乐vs玉米 L=${sep.left_cm}cm R=${sep.right_cm}cm</span>` : "");
    const paths = [];
    res.series.forEach((s) => {
      const shortName = s.label.split(" ")[0];
      const c0s = s.chunk0_steps || 0;
      paths.push(...splitChunkSeries(s.left_xyz, s.left_uv, s.color, `L·${shortName}`, c0s));
      paths.push(...splitChunkSeries(s.right_xyz, s.right_uv, s.color, `R·${shortName}`, c0s));
    });
    renderTrajPlot({
      bgTs: res.bg_ts,
      initLeftXyz: first.init_left_xyz,
      initRightXyz: first.init_right_xyz,
      initLeftUv: first.init_left_uv,
      initRightUv: first.init_right_uv,
      paths,
    });
    drawZGPlot(first, first.chunk0_steps || 0);
    $("traj-legend").textContent = "红 = 可乐罐 (cola can)，黄 = 玉米 (corn)，橙 = 胡萝卜 (carrot)；实线 = Chunk 0，虚线 = 开环外推。";
  }

  function drawAblationResult(res) {
    if (!res || !res.series || !res.series.length) return;
    const last = res.series[res.series.length - 1];
    const totSteps = last.total_steps || last.steps || (last.left_xyz || []).length;
    const totDur = last.total_duration_s != null ? last.total_duration_s : (totSteps / 30.0).toFixed(1);
    const titleEl = $("traj-card-title");
    if (titleEl) {
      titleEl.textContent = `离线 Dry-Run / ICL 消融 / 实时轨迹可视化 (${totSteps} 步 · ${totDur}s · 30 Hz)`;
    }
    const offTag = res.snapshot_source === "offline_snapshot" ? `<span class="metric-chip" style="border-color:#f59e0b;color:#f59e0b">离线快照</span>` : "";
    $("traj-metrics").innerHTML = offTag + res.series
      .map((s) => `<span class="metric-chip" style="border-color:${s.color}">${s.label}: 偏离无条件 L=${s.shift_from_uncond_cm.left_cm}cm R=${s.shift_from_uncond_cm.right_cm}cm</span>`)
      .join("");
    const paths = [];
    res.series.forEach((s) => {
      const c0s = s.chunk0_steps || 0;
      paths.push(...splitChunkSeries(s.left_xyz, s.left_uv, s.color, `L·${s.cfg}`, c0s));
      paths.push(...splitChunkSeries(s.right_xyz, s.right_uv, s.color, `R·${s.cfg}`, c0s));
    });
    renderTrajPlot({
      bgTs: res.bg_ts,
      initLeftXyz: last.init_left_xyz,
      initRightXyz: last.init_right_xyz,
      initLeftUv: last.init_left_uv,
      initRightUv: last.init_right_uv,
      paths,
    });
    drawZGPlot(last, last.chunk0_steps || 0);
    $("traj-legend").textContent = "灰 = CFG 0.0 (无条件)，蓝 = 1.0，紫 = 2.0，绿 = 2.5；实线 = Chunk 0，虚线 = 开环外推。";
  }

  function drawSwapResult(st) {
    if (!st || !st.baseline || !st.comparison) return;
    const a = st.baseline, b = st.comparison;
    $("traj-metrics").innerHTML = `
      <span class="metric-chip">A主导=${b.dominant_arm_A}</span>
      <span class="metric-chip">B主导=${b.dominant_arm_B}</span>
      <span class="metric-chip">L偏移=${b.shift_A_vs_B_cm.left_cm}cm</span>
      <span class="metric-chip">R偏移=${b.shift_A_vs_B_cm.right_cm}cm</span>
    `;
    renderTrajPlot({
      bgTs: b.bg_ts || a.bg_ts,
      initLeftXyz: b.chunk0.init_left_xyz,
      initRightXyz: b.chunk0.init_right_xyz,
      initLeftUv: b.chunk0.init_left_uv,
      initRightUv: b.chunk0.init_right_uv,
      paths: [
        { pts: a.chunk0.left_xyz, uvs: a.chunk0.left_uv, color: "#38bdf8", dashed: true, tag: "L·布局A" },
        { pts: a.chunk0.right_xyz, uvs: a.chunk0.right_uv, color: "#f59e0b", dashed: true, tag: "R·布局A" },
        { pts: b.chunk0.left_xyz, uvs: b.chunk0.left_uv, color: "#38bdf8", tag: "L·布局B" },
        { pts: b.chunk0.right_xyz, uvs: b.chunk0.right_uv, color: "#f59e0b", tag: "R·布局B" },
      ],
    });
    drawZGPlot(b.chunk0);
    $("traj-legend").textContent = "虚线 = 交换前布局 A，实线 = 交换后布局 B（同一条 Prompt）。";
  }

  // Status poll
  async function refreshStatus() {
    try {
      const s = await api("/api/status");
      const previous = lastStatus;
      lastStatus = s;
      if (s.workspace_align) updateAlignBadge(s.workspace_align);
      lastActiveResetPose = s.active_reset_pose || null;
      const target = lastActiveResetPose;
      updateAlignControls();
      const result = s.auto_align_result;
      const key = JSON.stringify([result && result.mode, result && result.updated_at, s.auto_align_preview_available]);
      if (key !== autoResultKey) {
        autoResultKey = key;
        const summary = showAutoAlign(result, s.auto_align_preview_available);
        if (previous && result && result.mode === "auto_run" && s.job_state !== "AUTO_ALIGN") {
          loadWorkspaceAlign();
          if (Date.now() - lastHudRefresh > 1000) refreshHud();
          showToast(summary, result.status !== "completed");
        }
      }
      if (target) {
        resetButton.textContent = `🔄 复位初始姿 (${target.short_label || target.pose_id})`;
        resetButton.title = `目标: ${target.pose_id} (${target.source})${resetOffset(target)} | torso=${JSON.stringify(target.torso_xyz)} | L=${JSON.stringify(target.left_xyz)} | R=${JSON.stringify(target.right_xyz)} | head=${JSON.stringify(target.head)}（仅移上半身，底盘锁死）`;
      } else {
        resetButton.textContent = "🔄 复位初始姿";
        resetButton.title = "等待复位目标";
      }

      $("pill-ros").className = "pill " + (s.ros_connected ? "pill-ok" : "pill-err");
      $("val-ros").textContent = s.ros_connected ? `在线 (${s.ros_ip})` : "断开";
      $("pill-srv").className = "pill " + (s.server_ok ? "pill-ok" : "pill-err");
      $("val-srv").textContent = s.server_ok ? "在线 cuda:0" : "离线";
      $("val-job").textContent = s.job_state;

      const pmeta = s.active_prompt_meta || {};
      $("active-prompt-kind").textContent = pmeta.kind || "-";
      $("ap-title").textContent = pmeta.task_key || pmeta.prompt_id || "未设置";
      $("ap-sub").textContent = `prompt_id=${pmeta.prompt_id || "-"} · cfg=${s.server_health ? s.server_health.prompt_cfg_scale : "-"} · dry_run=${s.server_health ? s.server_health.dry_run : "-"}`;

      renderStages(s.stages, s.stage_stats);
      renderPromptCatalog(s.prompts_catalog, pmeta);

      const sbsVisible = !$("viewport-sbs").classList.contains("hidden");
      if (sbsVisible) updateLiveSbsPrompt(true);

      const torso = $("p-torso");
      torso.style.color = "";
      torso.title = "";
      if (s.pose) {
        torso.textContent = JSON.stringify(s.pose.torso_xyz_m);
        if (s.pose.checks && s.pose.checks.torso_ok === false) {
          torso.style.color = "#f59e0b";
          torso.title = "当前腰部未对齐 pnp_0827 训练集 (目标 x≈0.191, z≈1.255)，建议先点击顶部「复位初始姿」";
        } else if (s.pose.checks && s.pose.checks.torso_ok === true) {
          torso.style.color = "#22c55e";
          torso.title = "腰部已对齐 pnp_0827 训练集初始位姿";
        }
        $("p-head").textContent = JSON.stringify(s.pose.head2_rad);
        $("p-larm").textContent = JSON.stringify(s.pose.left_arm_xyz_m);
        $("p-lgrip").textContent = `${s.pose.left_gripper}`;
        $("p-rarm").textContent = JSON.stringify(s.pose.right_arm_xyz_m);
        $("p-rgrip").textContent = `${s.pose.right_gripper}`;
      } else {
        torso.textContent = "-";
      }

      const lt = s.live_telemetry;
      if (lt && (s.job_state === "LIVE_ROLLOUT" || lt.status === "running")) {
        $("live-status").classList.remove("hidden");
        $("live-status").textContent = `LIVE ${lt.status} | chunks ${lt.chunks_executed}/${lt.max_chunks > 0 ? lt.max_chunks : "∞"} | ${lt.latest_chunk ? `lat=${lt.latest_chunk.latency_ms}ms lock=${lt.latest_chunk.locked_max_delta}` : ""}`;
        if (lt.latest_chunk) {
          const { phase, exec_steps } = lt.latest_chunk;
          if (phase) {
            const tag = phase === "post_grasp" ? `抓后(${exec_steps || 14}步)`
              : phase === "pre_grasp" ? `抓前(${exec_steps || 6}步)` : `定长(${exec_steps || "-"})`;
            $("live-status").textContent += ` | ${tag}`;
          }
          renderTrajPlot({
            bgTs: s.traj_bg_meta ? s.traj_bg_meta.bg_ts : 0,
            initLeftXyz: s.pose ? s.pose.left_arm_xyz_m : null,
            initRightXyz: s.pose ? s.pose.right_arm_xyz_m : null,
            initLeftUv: lt.latest_chunk.init_left_uv,
            initRightUv: lt.latest_chunk.init_right_uv,
            paths: [
              { pts: lt.latest_chunk.left_xyz, uvs: lt.latest_chunk.left_uv, color: "#38bdf8", tag: "L live" },
              { pts: lt.latest_chunk.right_xyz, uvs: lt.latest_chunk.right_uv, color: "#f59e0b", tag: "R live" },
            ],
          });
          drawZGPlot(lt.latest_chunk);
        }
      } else {
        $("live-status").classList.add("hidden");
      }

      if (s.hud_metrics) updateHudUI(s.hud_metrics);
      if (s.camera_calib) updateCalibChip(s.camera_calib);
      if (s.experiment_summary) {
        const es = s.experiment_summary;
        const rateTxt = es.live_pass_rate_pct != null ? ` · 成功率 ${es.live_pass_rate_pct}%` : "";
        $("trials-summary").textContent =
          `真机 ${es.live_trials} 次 (🎥 ${es.live_with_video}/${es.live_trials}) · ✅ ${es.live_success} · ❌ ${es.live_fail} · ⏳ ${es.live_pending} 待判定${rateTxt}`;
      }
      if (
        s.last_finished_trial &&
        s.last_finished_trial.outcome === "pending" &&
        !promptedTrialIds.has(s.last_finished_trial.trial_id) &&
        !dual.open
      ) {
        promptedTrialIds.add(s.last_finished_trial.trial_id);
        refreshTrials();
        openTrialReplayModal(s.last_finished_trial);
      }
      if (!lastDryResult && !lastCompareResult && !lastAblationResult && s.last_dry_run) {
        lastDryResult = s.last_dry_run;
        drawDryResult(lastDryResult);
      }
    } catch (_) {}
  }

  loadTrajBg(Date.now());
  redrawCurrentPlot();
  loadWorkspaceAlign();
  refreshStatus();
  refreshTrials();
  setInterval(refreshStatus, 1000);
})();
