const state = {
  filter: "ALL",
  selectedPartId: null,
  heartbeat: {
    status: "OFFLINE",
    fps: 0,
    threshold_review: 0.0677,
    threshold_ng: 0.0927,
  },
  recentScores: [],
  inspectionsCache: [],
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* 탭 전환 */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${target}`).classList.add("active");

    if (target === "history") loadHistory();
    if (target === "control") loadControlLogs();
  });
});

/* KPI 및 차트 업데이트 */
function renderSummary(summary) {
  if (!summary) return;
  document.getElementById("kpi-total").textContent = summary.total ?? 0;
  document.getElementById("kpi-yield").textContent = `${Number(summary.yield_rate ?? 0).toFixed(1)}%`;
  document.getElementById("kpi-review").textContent = summary.review_count ?? 0;
  document.getElementById("kpi-ng").textContent = summary.ng_count ?? 0;
  document.getElementById("kpi-latency").textContent = `${Number(summary.avg_latency_ms ?? 0).toFixed(1)} ms`;

  state.recentScores = summary.recent_scores || [];
  drawScoreChart();
}

function renderHeartbeat(hb) {
  if (!hb) return;
  state.heartbeat = { ...state.heartbeat, ...hb };
  const status = hb.status || "OFFLINE";
  const badge = document.getElementById("badge-engine");
  badge.textContent = `엔진: ${status} (${Number(hb.fps ?? 0).toFixed(1)} FPS)`;
  badge.className = "pill " + (status === "RUNNING" ? "ok" : status === "PAUSED" ? "danger" : "muted");

  const rev = Number(hb.threshold_review ?? 0.0677).toFixed(4);
  const ng = Number(hb.threshold_ng ?? 0.0927).toFixed(4);
  document.getElementById("header-meta").textContent = `REV ${rev} / NG ${ng}`;
  document.getElementById("ctrl-engine-status").textContent = status;
  document.getElementById("ctrl-cur-review").textContent = rev;
  document.getElementById("ctrl-cur-ng").textContent = ng;

  drawScoreChart();
}

function renderLatestPart(item) {
  if (!item) return;
  document.getElementById("live-part-id").textContent = item.part_id;
  document.getElementById("live-score").textContent = Number(item.anomaly_score).toFixed(4);
  document.getElementById("live-latency").textContent = `${Number(item.latency_ms).toFixed(1)} ms`;
  document.getElementById("live-hint").textContent = item.defect_hint || "-";
  document.getElementById("live-time").textContent = (item.timestamp || "").replace("T", " ");

  const verdictEl = document.getElementById("live-verdict");
  verdictEl.textContent = item.verdict;
  verdictEl.className = `verdict ${item.verdict}`;

  if (item.raw_img_url) document.getElementById("live-raw-img").src = item.raw_img_url;
  if (item.heatmap_url) document.getElementById("live-heat-img").src = item.heatmap_url;
}

/* 외부 라이브러리 없는 오프라인 Canvas 추이 차트 */
function drawScoreChart() {
  const canvas = document.getElementById("score-chart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const pad = { top: 20, right: 20, bottom: 28, left: 46 };

  ctx.clearRect(0, 0, W, H);

  const points = state.recentScores;
  const thRev = Number(state.heartbeat.threshold_review ?? 0.0677);
  const thNg = Number(state.heartbeat.threshold_ng ?? 0.0927);

  const maxScore = Math.max(
    thNg * 1.35,
    ...points.map((p) => Number(p.anomaly_score || 0)),
    0.15
  );
  const chartW = W - pad.left - pad.right;
  const chartH = H - pad.top - pad.bottom;

  const yPos = (val) => pad.top + chartH * (1 - Math.min(val / maxScore, 1));

  // Y축 눈금선
  ctx.strokeStyle = "#e2e8f0";
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const val = (maxScore / 4) * i;
    const y = yPos(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(3), 6, y + 4);
  }

  // REVIEW / NG 임계선
  const drawThreshold = (val, color) => {
    const y = yPos(val);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.restore();
  };
  drawThreshold(thRev, "#92400e");
  drawThreshold(thNg, "#dc2626");

  if (!points.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px Segoe UI, sans-serif";
    ctx.fillText("검사 데이터 수신 대기 중...", pad.left + 20, H / 2);
    return;
  }

  // 선 그래프
  const stepX = points.length > 1 ? chartW / (points.length - 1) : 0;
  ctx.strokeStyle = "#1d4ed8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach((p, idx) => {
    const x = pad.left + idx * stepX;
    const y = yPos(Number(p.anomaly_score));
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // 점 색상 표시
  points.forEach((p, idx) => {
    const x = pad.left + idx * stepX;
    const y = yPos(Number(p.anomaly_score));
    ctx.fillStyle =
      p.verdict === "NG" ? "#dc2626" : p.verdict === "REVIEW" ? "#92400e" : "#1d4ed8";
    ctx.beginPath();
    ctx.arc(x, y, 3.5, 0, Math.PI * 2);
    ctx.fill();
  });
}

/* 검사 이력 & 재판정 */
async function loadHistory() {
  const res = await fetch(`/api/inspections?verdict=${state.filter}&limit=50`);
  const data = await res.json();
  state.inspectionsCache = data.items || [];
  renderHistoryTable();
}

function renderHistoryTable() {
  const tbody = document.getElementById("history-tbody");
  if (!state.inspectionsCache.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-state">조건에 해당하는 검사 이력이 없습니다.</td></tr>`;
    return;
  }
  tbody.innerHTML = state.inspectionsCache
    .map(
      (item) => `
      <tr data-part-id="${escapeHtml(item.part_id)}">
        <td><strong>${escapeHtml(item.part_id)}</strong></td>
        <td><span class="verdict ${escapeHtml(item.verdict)}">${escapeHtml(item.verdict)}</span></td>
        <td>${Number(item.anomaly_score).toFixed(4)}</td>
        <td>${Number(item.latency_ms).toFixed(1)}</td>
        <td>${escapeHtml(item.operator_note || "-")}</td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr[data-part-id]").forEach((row) => {
    row.addEventListener("click", () => {
      const part = state.inspectionsCache.find((x) => x.part_id === row.dataset.partId);
      if (part) openDetail(part);
    });
  });
}

function openDetail(item) {
  state.selectedPartId = item.part_id;
  document.getElementById("detail-empty").style.display = "none";
  document.getElementById("detail-box").style.display = "block";
  document.getElementById("detail-part-id").textContent = item.part_id;
  document.getElementById("detail-meta").textContent =
    `점수 ${Number(item.anomaly_score).toFixed(4)} · 유형 ${item.defect_hint || "-"} · ${(item.timestamp || "").replace("T", " ")}`;
  document.getElementById("detail-raw-img").src = item.raw_img_url || "";
  document.getElementById("detail-heat-img").src = item.heatmap_url || "";
  document.getElementById("detail-verdict-select").value = item.verdict;
  document.getElementById("detail-note-input").value = item.operator_note || "";
  document.getElementById("detail-feedback").textContent = "";
}

document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.filter = btn.dataset.filter;
    loadHistory();
  });
});

document.getElementById("btn-refresh-history").addEventListener("click", loadHistory);

document.getElementById("btn-save-note").addEventListener("click", async () => {
  if (!state.selectedPartId) return;
  const finalVerdict = document.getElementById("detail-verdict-select").value;
  const note = document.getElementById("detail-note-input").value.trim();

  const res = await fetch(`/api/inspections/${encodeURIComponent(state.selectedPartId)}/note`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ operator_note: note, final_verdict: finalVerdict }),
  });
  const feedback = document.getElementById("detail-feedback");
  if (res.ok) {
    const data = await res.json();
    renderSummary(data.summary);
    await loadHistory();
    feedback.textContent = "재판정 및 메모가 SQLite에 저장되었습니다.";
  } else {
    feedback.textContent = "저장에 실패했습니다.";
  }
});

/* 원격 제어 & 제어 로그 */
async function sendControl(payload) {
  const feedback = document.getElementById("ctrl-feedback");
  try {
    const res = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      feedback.textContent = `전송 실패: ${data.detail || res.status}`;
      return;
    }
    feedback.textContent = `명령 전송 완료: ${payload.command}`;
    await loadControlLogs();
  } catch (err) {
    feedback.textContent = `네트워크 오류: ${err.message}`;
  }
}

async function loadControlLogs() {
  const res = await fetch("/api/control/logs?limit=20");
  const data = await res.json();
  const tbody = document.getElementById("control-log-tbody");
  const items = data.items || [];
  if (!items.length) {
    tbody.innerHTML = `<tr><td colspan="3" class="empty-state">제어 이력이 없습니다.</td></tr>`;
    return;
  }
  tbody.innerHTML = items
    .map(
      (log) => `
      <tr>
        <td>${escapeHtml((log.timestamp || "").replace("T", " "))}</td>
        <td><strong>${escapeHtml(log.command)}</strong></td>
        <td><code>${escapeHtml(log.payload_json)}</code></td>
      </tr>`
    )
    .join("");
}

document.getElementById("btn-pause").addEventListener("click", () => sendControl({ command: "PAUSE" }));
document.getElementById("btn-resume").addEventListener("click", () => sendControl({ command: "RESUME" }));
document.getElementById("btn-refresh-logs").addEventListener("click", loadControlLogs);
document.getElementById("btn-set-threshold").addEventListener("click", () => {
  const rev = parseFloat(document.getElementById("input-review").value);
  const ng = parseFloat(document.getElementById("input-ng").value);
  if (Number.isNaN(rev) || Number.isNaN(ng) || rev >= ng) {
    document.getElementById("ctrl-feedback").textContent = "REVIEW 임계치는 NG 임계치보다 작아야 합니다.";
    return;
  }
  sendControl({ command: "SET_THRESHOLD", threshold_review: rev, threshold_ng: ng });
});

/* WebSocket 실시간 연결 + 자동 재접속 */
function connectWebSocket() {
  const wsBadge = document.getElementById("badge-ws");
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${protocol}://${location.host}/ws`);

  ws.onopen = () => {
    wsBadge.textContent = "WebSocket 연결됨";
    wsBadge.className = "pill ok";
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "init") {
      renderSummary(msg.summary);
      renderHeartbeat(msg.heartbeat);
      if (msg.recent && msg.recent.length > 0) {
        renderLatestPart(msg.recent[0]);
      }
    } else if (msg.type === "inspection") {
      renderLatestPart(msg.data);
      renderSummary(msg.summary);
      if (document.getElementById("tab-history").classList.contains("active")) {
        loadHistory();
      }
    } else if (msg.type === "heartbeat") {
      renderHeartbeat(msg.data);
    } else if (msg.type === "control") {
      if (document.getElementById("tab-control").classList.contains("active")) {
        loadControlLogs();
      }
    }
  };

  ws.onclose = () => {
    wsBadge.textContent = "WebSocket 재연결 중...";
    wsBadge.className = "pill danger";
    setTimeout(connectWebSocket, 2000);
  };
}

connectWebSocket();
loadHistory();
loadControlLogs();