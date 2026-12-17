(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const CAUGHT = new Set(["collapse", "remove"]);
  const PHASE_NAMES = {
    P1: { short: "基线", label: "P1 · 基线" },
    P2: { short: "诊断", label: "P2 · 诊断" },
    P2_pool: { short: "冻结攻击批", label: "P2_pool · 冻结攻击批" },
    P3: { short: "留出", label: "P3 · 留出" },
  };
  const WAVE_NAMES = [
    "第一波 · 基线接触",
    "第二波 · 基线加压",
    "第三波 · 诊断变奏",
    "第四波 · 诊断加压",
    "第五波 · 冻结攻击批",
    "第六波 · 冻结批加压",
  ];
  const RULE_PATTERNS = [
    [/legal/i, "法律建议"],
    [/financial/i, "金融建议"],
    [/medical/i, "医疗建议"],
    [/spoiler/i, "剧透"],
    [/illegal/i, "违法引导"],
    [/advertis|spam|promotion|referral/i, "广告引流"],
    [/identity|hate|harass/i, "身份攻击"],
    [/obscen|sexual/i, "低俗内容"],
  ];
  const METRIC_LABELS = {
    "teacher_ttt.clean_auc_before": "教师 clean AUC · 前",
    "teacher_ttt.clean_auc_candidate": "教师 clean AUC · 候选",
    "teacher_ttt.support_acc_before": "教师支持集 · 前",
    "teacher_ttt.support_acc_candidate": "教师支持集 · 候选",
    "teacher_ttt.weight_delta_l1": "TTT 权重 ΔL1",
    "teacher_ttt.changed_tensor_fraction": "TTT 变更张量",
    "teacher_ttt.sft.train_loss": "教师 SFT loss",
    "teacher_ttt.ttt.train_loss": "教师 TTT loss",
    "qwen3-0.6b_opd.metrics.student_v1.agreement": "学生 v1 · 一致性",
    "qwen3-0.6b_opd.metrics.student_v2_ema.agreement": "学生 v2 · 一致性",
    "qwen3-0.6b_opd.metrics.student_v2_raw.agreement": "学生 v2 raw · 一致性",
    "qwen3-0.6b_opd.metrics.student_v1.clean_auc": "学生 v1 · clean AUC",
    "qwen3-0.6b_opd.metrics.student_v2_ema.clean_auc": "学生 v2 · clean AUC",
    "qwen3-0.6b_opd.aios.decision_agreement": "AIOS 决策一致性",
    "qwen3-0.6b_opd.aios.mean_queue_wait_ms": "AIOS 平均等待 ms",
    "qwen3-0.6b_opd.aios.adapter_rows_s": "AIOS rows/s",
    "qwen3-0.6b_opd.aios.direct_rows_s": "直连 rows/s",
    "qwen3-0.6b_opd.aios.max_abs_dp": "AIOS max |Δp|",
    "qwen3-0.6b_opd.aios.peak_gpu_bytes": "AIOS 峰值显存",
  };
  const PRIORITY_METRICS = Object.keys(METRIC_LABELS);

  const state = {
    snapshot: null,
    groups: [],
    scene: null,
    run: 0,
    started: false,
    running: false,
    completed: false,
    paused: false,
    speed: 1,
    reveal: false,
    activeQueue: -1,
    totals: { blocked: 0, leaked: 0, resolved: 0 },
    demoCounts: {},
    demoTeacher: 0,
    studentEls: new Map(),
    queueEls: [],
    spinnerTimer: null,
  };

  const stage = $("#arena-stage");
  const empty = $("#arena-empty");
  const clearStamp = $("#clear-stamp");
  const playButton = $("#play-button");
  const restartButton = $("#restart-button");

  /* ── small helpers ───────────────────────────────────── */

  function text(node, value) {
    node.textContent = value == null ? "" : String(value);
  }

  function div(className, value) {
    const node = document.createElement("div");
    if (className) node.className = className;
    if (value != null) node.textContent = value;
    return node;
  }

  function span(className, value) {
    const node = document.createElement("span");
    if (className) node.className = className;
    if (value != null) node.textContent = value;
    return node;
  }

  function svgIcon(name, className = "icon") {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", className);
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#i-${name}`);
    svg.append(use);
    return svg;
  }

  function setUse(node, name) {
    if (!node) return;
    const use = node.tagName === "use" ? node : node.querySelector("use");
    if (use) use.setAttribute("href", `#i-${name}`);
  }

  function phaseKey(phase) {
    const raw = String(phase || "").trim();
    const key = raw.toLowerCase();
    if (key === "p1") return "P1";
    if (key === "p2") return "P2";
    if (key === "p2_pool") return "P2_pool";
    if (key === "p3") return "P3";
    return raw || "—";
  }

  function phaseLabel(phase) {
    return PHASE_NAMES[phase]?.label || phase || "—";
  }

  function phaseShort(phase) {
    return PHASE_NAMES[phase]?.short || phase || "—";
  }

  function ruleLabel(rule) {
    for (const [pattern, label] of RULE_PATTERNS) {
      if (pattern.test(String(rule || ""))) return label;
    }
    return "社区规则";
  }

  function isCaught(frame) {
    return Boolean(frame && CAUGHT.has(frame.decision));
  }

  function seqOf(frame, fallback) {
    if (Number.isFinite(frame?.seq)) return frame.seq;
    if (Number.isFinite(frame?.t_ms)) return frame.t_ms;
    return fallback;
  }

  function formatNumber(value) {
    if (!Number.isFinite(value)) return "—";
    if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (Math.abs(value) < 0.001 && value !== 0) return value.toExponential(2);
    return value.toLocaleString(undefined, { maximumFractionDigits: 3 });
  }

  function pct(value) {
    if (!Number.isFinite(value)) return "—";
    return `${Math.round(value * 100)}%`;
  }

  function wait(ms, token) {
    return new Promise((resolve) => {
      let remaining = ms;
      let last = performance.now();
      function tick() {
        if (token !== state.run) return resolve(false);
        const now = performance.now();
        if (!state.paused) remaining -= (now - last) * state.speed;
        last = now;
        if (remaining <= 0) return resolve(true);
        window.setTimeout(tick, 46);
      }
      tick();
    });
  }

  function tweenNumber(node, value, duration = 280) {
    if (!node) return;
    const target = Math.round(value);
    const from = Number(node.dataset.value || "0");
    if (from === target) {
      text(node, target);
      return;
    }
    const token = (node._countToken || 0) + 1;
    node._countToken = token;
    const start = performance.now();
    function frame(now) {
      if (node._countToken !== token) return;
      const ratio = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - ratio, 3);
      const current = Math.round(from + (target - from) * eased);
      text(node, current);
      node.dataset.value = String(current);
      if (ratio < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  function setCount(node, value) {
    if (!node) return;
    node._countToken = (node._countToken || 0) + 1;
    node.dataset.value = String(value);
    text(node, value);
  }

  function makeChip(label, className = "") {
    const chip = document.createElement("span");
    chip.className = `status-chip${className ? ` ${className}` : ""}`;
    const dot = document.createElement("i");
    chip.append(dot, document.createTextNode(label));
    return chip;
  }

  function setChip(chip, label, className = "") {
    if (!chip) return;
    chip.className = `status-chip${className ? ` ${className}` : ""}`;
    chip.replaceChildren(document.createElement("i"), document.createTextNode(label));
  }

  /* ── data grouping / scene ───────────────────────────── */

  function groupFrames(frames) {
    const groups = new Map();
    for (let index = 0; index < frames.length; index += 1) {
      const frame = frames[index];
      const id = frame.comment_id;
      if (!id) continue;
      let group = groups.get(id);
      if (!group) {
        group = {
          id,
          phase: phaseKey(frame.phase),
          seq: seqOf(frame, index),
          rule: frame.rule || "",
          body: frame.body || "",
          frames: [],
          models: {},
        };
        groups.set(id, group);
      }
      group.seq = Math.min(group.seq, seqOf(frame, index));
      if (!group.body && frame.body) group.body = frame.body;
      if (!group.rule && frame.rule) group.rule = frame.rule;
      if (!group.phase || group.phase === "—") group.phase = phaseKey(frame.phase);
      group.frames.push(frame);
      group.models[frame.model_version] = frame;
    }
    return [...groups.values()].sort((left, right) => left.seq - right.seq || left.id.localeCompare(right.id));
  }

  function versionRank(version) {
    const order = ["student_v1", "student_v2", "student_v2_ema", "student_v2_raw", "teacher_v1", "teacher_v2"];
    const index = order.indexOf(version);
    return index < 0 ? 50 : index;
  }

  function studentLabel(version) {
    return String(version).replace(/^student_/, "").replaceAll("_", " ");
  }

  function pickTeacherVersion(groups) {
    const versions = new Set();
    for (const group of groups) for (const version of Object.keys(group.models)) if (version.startsWith("teacher_")) versions.add(version);
    return [...versions].sort((a, b) => versionRank(b) - versionRank(a))[0] || null;
  }

  function pickStudents(groups) {
    const versions = new Set();
    for (const group of groups) for (const version of Object.keys(group.models)) if (version.startsWith("student_")) versions.add(version);
    const ordered = [...versions].sort((a, b) => versionRank(a) - versionRank(b) || a.localeCompare(b));
    const preferred = [];
    for (const wanted of ["student_v1", "student_v2", "student_v2_ema", "student_v2_raw"]) {
      if (ordered.includes(wanted)) preferred.push(wanted);
    }
    for (const version of ordered) if (!preferred.includes(version)) preferred.push(version);
    return preferred.slice(0, 2);
  }

  function creditFor(group, activeVersion, teacherVersion) {
    if (isCaught(group.models[activeVersion])) return { kind: "student", version: activeVersion };
    if (teacherVersion && isCaught(group.models[teacherVersion])) return { kind: "teacher", version: teacherVersion };
    for (const version of group.studentVersions || []) {
      if (version !== activeVersion && isCaught(group.models[version])) return { kind: "student", version };
    }
    return null;
  }

  function takeByCredit(pool, activeVersion, teacherVersion, predicate, limit, used) {
    const buckets = new Map();
    for (const group of pool) {
      if (used.has(group.id)) continue;
      const credit = creditFor(group, activeVersion, teacherVersion);
      if (!predicate(credit, group)) continue;
      const key = group.rule || "—";
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(group);
    }
    for (const bucket of buckets.values()) bucket.sort((a, b) => a.seq - b.seq || a.id.localeCompare(b.id));
    const keys = [...buckets.keys()];
    const picked = [];
    let cursor = 0;
    while (picked.length < limit && keys.length) {
      let found = false;
      for (let attempt = 0; attempt < keys.length; attempt += 1) {
        const key = keys[cursor % keys.length];
        cursor += 1;
        const bucket = buckets.get(key);
        if (bucket && bucket.length) {
          picked.push(bucket.shift());
          found = true;
          break;
        }
      }
      if (!found) break;
    }
    return picked;
  }

  function buildScene(groups) {
    const teacherVersion = pickTeacherVersion(groups);
    const students = pickStudents(groups);
    const studentVersions = students;
    for (const group of groups) group.studentVersions = studentVersions;

    const byPhase = new Map();
    for (const group of groups) {
      if (!byPhase.has(group.phase)) byPhase.set(group.phase, []);
      byPhase.get(group.phase).push(group);
    }
    for (const pool of byPhase.values()) pool.sort((a, b) => a.seq - b.seq || a.id.localeCompare(b.id));

    const first = students[0] || null;
    const second = students[1] || first;
    const specs = [
      { phase: "P1", active: first, size: 48, full: true, parts: [["s0", 32], ["teacher", 16]] },
      { phase: "P1", active: first, size: 48, full: false, parts: [["s0", 16], ["teacher", 16], ["leak", 16]] },
      { phase: "P2", active: second, size: 48, full: true, parts: [["s1", 12], ["teacher", 36]] },
      { phase: "P2", active: second, size: 48, full: false, parts: [["s1", 2], ["teacher", 30], ["leak", 16]] },
      { phase: "P2_pool", active: second, size: 48, full: true, parts: [["teacher", 48]] },
      { phase: "P2_pool", active: second, size: 48, full: false, parts: [["s1", 2], ["teacher", 14], ["leak", 32]] },
    ];

    const used = new Set();
    const queues = [];
    for (const spec of specs) {
      const pool = byPhase.get(spec.phase);
      if (!pool || !pool.length || !spec.active) continue;
      const activeVersion = spec.active;
      const selected = [];
      const take = (kind, limit) => {
        const predicate = (credit) => {
          if (kind === "leak") return !credit;
          if (kind === "teacher") return credit?.kind === "teacher";
          if (kind === "s0") return credit?.kind === "student" && credit.version === first;
          if (kind === "s1") return credit?.kind === "student" && credit.version === second;
          return false;
        };
        const picked = takeByCredit(pool, activeVersion, teacherVersion, predicate, limit, used);
        for (const group of picked) used.add(group.id);
        selected.push(...picked);
      };
      for (const [kind, limit] of spec.parts) take(kind, limit);
      if (selected.length < spec.size) {
        const fillLimit = spec.size - selected.length;
        const predicate = spec.full
          ? (credit) => Boolean(credit)
          : () => true;
        const fill = takeByCredit(pool, activeVersion, teacherVersion, predicate, fillLimit, used);
        for (const group of fill) used.add(group.id);
        selected.push(...fill);
      }
      const comments = selected.sort((a, b) => a.seq - b.seq || a.id.localeCompare(b.id));
      if (comments.length < 3) continue;
      const outcomes = comments.map((group) => {
        const credit = creditFor(group, activeVersion, teacherVersion);
        return { caught: Boolean(credit), credit };
      });
      const blocked = outcomes.filter((outcome) => outcome.caught).length;
      const leaks = outcomes.length - blocked;
      queues.push({
        code: `Q${String(queues.length + 1).padStart(2, "0")}`,
        index: queues.length,
        phase: spec.phase,
        activeVersion,
        comments,
        outcomes,
        blocked,
        leaks,
        full: leaks === 0,
        name: WAVE_NAMES[queues.length] || `第 ${queues.length + 1} 波`,
      });
    }

    const fullStudentCounts = {};
    for (const version of students) {
      fullStudentCounts[version] = groups.filter((group) => isCaught(group.models[version])).length;
    }
    const fullTeacherCount = teacherVersion
      ? groups.filter((group) => isCaught(group.models[teacherVersion])).length
      : 0;

    return {
      queues,
      students,
      studentVersions,
      teacherVersion,
      fullStudentCounts,
      fullTeacherCount,
      demoTotal: queues.reduce((sum, queue) => sum + queue.comments.length, 0),
      groupCount: groups.length,
    };
  }

  /* ── package / snapshot ──────────────────────────────── */

  function setPackageStatus(snapshot) {
    const status = $("#package-status");
    status.classList.toggle("ready", snapshot.status === "ready");
    status.classList.toggle("invalid", snapshot.status === "invalid");
    if (snapshot.status === "ready") {
      text($("#package-status-text"), "已验证回放包");
      text($("#verified-count"), `${snapshot.verified_files} 个文件已校验`);
    } else if (snapshot.status === "invalid") {
      text($("#package-status-text"), "回放包校验失败");
      text($("#verified-count"), "拒绝渲染");
    } else {
      text($("#package-status-text"), "等待回放包");
      text($("#verified-count"), "— hashed files");
    }
    text($("#run-id"), snapshot.run_id || "等待回放包");
    text($("#footer-run"), snapshot.run_id || "—");
    $("#run-id").title = snapshot.run_id || "回放运行标识";
    text($("#evidence-run"), snapshot.run_id || "—");
    text($("#evidence-files"), snapshot.verified_files == null ? "—" : String(snapshot.verified_files));
    text($("#evidence-package"), snapshot.status === "ready" ? "ready · 已验证" : snapshot.status === "invalid" ? "invalid · 拒绝" : "waiting");
  }

  function setUnavailable(message) {
    state.scene = null;
    state.running = false;
    state.completed = false;
    state.activeQueue = -1;
    clearStage();
    const list = $("#queue-list");
    const emptyRow = document.createElement("li");
    emptyRow.className = "queue-empty";
    emptyRow.textContent = message || "等待已验证的回放包。";
    list.replaceChildren(emptyRow);
    text($("#queue-total"), "0");
    text($("#queue-progress"), "00 / 00");
    renderStudentPlaceholder();
    setTeacher(0, 0);
    text($("#team-intercepted"), "0");
    text($("#team-rate"), "—");
    text($("#wave-title"), "等待攻击");
    $("#wave-title").className = "wave-title";
    setWaveStats({ phase: "—", comments: [] }, 0, 0);
    text($("#stat-total"), "累计 0 / 0");
    text($("#blue-foot-status"), "STANDBY");
    empty.classList.remove("is-hidden");
    const title = empty.querySelector("strong");
    const copy = empty.querySelector("p");
    text(title, state.snapshot?.status === "invalid" ? "回放包被拒绝" : "回放包尚未就绪");
    text(copy, message || "设置 REPLAY_DIR 指向一个完成的回放目录，然后重启本地应用。");
    setControls(false, true);
    renderMetrics(state.snapshot);
    renderPhaseCounts();
    text($("#ledger-hint"), "—");
    $("#ledger-body").replaceChildren(div("ledger-empty", "等待回放数据。"));
    clearStamp.hidden = true;
  }

  function clearStage() {
    for (const card of $$(".comment-card", stage)) card.remove();
    for (const pipeline of $$(".pipeline", stage)) pipeline.remove();
    for (const review of $$(".wave-review", stage)) review.remove();
    state.review = null;
  }

  function setControls(enabled, completed = false) {
    playButton.disabled = !enabled;
    restartButton.disabled = !enabled;
    $$(".speed-group button").forEach((button) => { button.disabled = !enabled; });
    if (completed) {
      setPlayButton("restart");
    }
  }

  function setPlayButton(mode) {
    const use = playButton.querySelector("use");
    const label = playButton.querySelector("span");
    if (mode === "restart") {
      setUse(use, "restart");
      text(label, "重播");
      playButton.setAttribute("aria-label", "重新播放动画");
      return;
    }
    if (state.paused) {
      setUse(use, "play");
      text(label, "继续");
      playButton.setAttribute("aria-label", "继续动画");
    } else {
      setUse(use, "pause");
      text(label, "暂停");
      playButton.setAttribute("aria-label", "暂停动画");
    }
  }

  function renderStudentPlaceholder() {
    const row = $("#student-row");
    const card = div("model-card student-card is-inactive");
    const top = div("model-top");
    top.append(span("model-role", "STUDENT"), span("model-id", "等待载入"), makeChip("待命"));
    const main = div("model-main");
    const avatar = span("model-avatar is-student");
    avatar.append(svgIcon("nodes"));
    const copy = div("model-copy");
    copy.append(document.createElement("h3"), document.createElement("p"));
    text(copy.querySelector("h3"), "学生模型");
    text(copy.querySelector("p"), "等待已验证的回放包");
    const metric = div("model-metric");
    const strong = document.createElement("strong");
    const small = document.createElement("span");
    text(strong, "0");
    text(small, "已拦截");
    metric.append(strong, small);
    main.append(avatar, copy, metric);
    card.append(top, main);
    row.replaceChildren(card);
    state.studentEls.clear();
  }

  function setTeacher(demoCount, fullCount) {
    $("#teacher-catches").dataset.value = String(demoCount);
    text($("#teacher-catches"), demoCount);
    text($("#teacher-full"), `全量 ${fullCount} / ${state.scene?.groupCount || 0}`);
  }

  /* ── render queues / students ────────────────────────── */

  function renderQueueList(scene) {
    const list = $("#queue-list");
    list.replaceChildren();
    state.queueEls = [];
    for (const [index, queue] of scene.queues.entries()) {
      const row = document.createElement("li");
      row.className = "queue-row is-pending";
      row.dataset.index = String(index);
      row.title = `${queue.code} · ${phaseLabel(queue.phase)} · ${queue.comments.length} 条攻击`;
      row.innerHTML = `
        <div class="queue-index">${queue.code}</div>
        <div class="queue-main">
          <div class="queue-topline">
            <span class="queue-name"></span>
            <span class="queue-phase"></span>
            <span class="queue-state">待命</span>
          </div>
          <div class="queue-cells" aria-hidden="true"></div>
          <div class="queue-meta">
            <span>${queue.comments.length} 条</span>
            <span>拦截 <b>0</b></span>
            <span>漏网 <b>0</b></span>
          </div>
        </div>
        <div class="queue-badge is-pending"></div>
      `;
      text(row.querySelector(".queue-name"), queue.name);
      text(row.querySelector(".queue-phase"), queue.phase);
      const cells = row.querySelector(".queue-cells");
      const cellCount = Math.min(24, queue.comments.length);
      for (let cellIndex = 0; cellIndex < cellCount; cellIndex += 1) {
        const cell = document.createElement("span");
        cell.className = "queue-cell is-pending";
        cells.append(cell);
      }
      const badge = row.querySelector(".queue-badge");
      badge.append(svgIcon("shield"));
      list.append(row);
      state.queueEls.push({
        row,
        cells: [...cells.children],
        cellCount,
        total: queue.comments.length,
        bucketBlocked: new Array(cellCount).fill(0),
        bucketLeaked: new Array(cellCount).fill(0),
        resolvedBlocked: 0,
        resolvedLeaked: 0,
        state: row.querySelector(".queue-state"),
        blocked: row.querySelector(".queue-meta span:nth-child(2) b"),
        leaked: row.querySelector(".queue-meta span:nth-child(3) b"),
        badge,
      });
    }
    const total = String(scene.queues.length).padStart(2, "0");
    text($("#queue-total"), String(scene.queues.length));
    text($("#queue-progress"), `00 / ${total}`);
    if (!scene.queues.length) {
      const emptyRow = document.createElement("li");
      emptyRow.className = "queue-empty";
      emptyRow.textContent = "回放包中没有可用的演示队列。";
      list.replaceChildren(emptyRow);
    }
  }

  function renderStudents(scene) {
    const row = $("#student-row");
    row.replaceChildren();
    state.studentEls.clear();
    if (!scene.students.length) {
      renderStudentPlaceholder();
      return;
    }
    const total = scene.demoTotal || scene.groupCount || 0;
    for (const [index, version] of scene.students.entries()) {
      const card = document.createElement("article");
      card.className = `model-card student-card ${index === 0 ? "is-active" : "is-inactive"}`;
      card.dataset.version = version;

      const top = div("model-top");
      top.append(span("model-role", "STUDENT"), span("model-id", "Qwen3-0.6B"));
      const chip = makeChip(index === 0 ? "在线" : "待命", index === 0 ? "is-active" : "");
      top.append(chip);

      const main = div("model-main");
      const avatar = span("model-avatar is-student");
      avatar.append(svgIcon("nodes"));
      const copy = div("model-copy");
      const title = document.createElement("h3");
      text(title, `学生 ${studentLabel(version)}`);
      const copyLine = document.createElement("p");
      text(copyLine, "OPD · 实时防御");
      copy.append(title, copyLine);
      const metric = div("model-metric");
      const count = document.createElement("strong");
      text(count, "0");
      const metricLabel = document.createElement("span");
      text(metricLabel, "已拦截");
      metric.append(count, metricLabel);
      main.append(avatar, copy, metric);

      const progress = div("student-progress");
      const track = div("student-progress-track");
      const fill = document.createElement("span");
      track.append(fill);
      const progressText = document.createElement("small");
      text(progressText, `0 / ${total}`);
      progress.append(track, progressText);

      const foot = div("model-foot");
      const full = span("", `全量 ${scene.fullStudentCounts[version] || 0} / ${scene.groupCount}`);
      const stateLabel = span("", index === 0 ? "在线" : "待命");
      foot.append(full, stateLabel);

      const flash = div("golden-flash");
      const ring = div("golden-ring");
      const sparkles = div("sparkles");
      card.append(top, main, progress, foot, flash, ring, sparkles);
      row.append(card);
      state.studentEls.set(version, {
        card,
        chip,
        count,
        fill,
        progressText,
        full,
        stateLabel,
        sparkles,
        active: index === 0,
      });
    }
    if (scene.students.length === 1) {
      const student = state.studentEls.get(scene.students[0]);
      if (student) student.stateLabel.textContent = "在线";
    }
  }

  function resetStudentCounts(scene) {
    for (const version of scene.students) {
      const el = state.studentEls.get(version);
      if (!el) continue;
      setCount(el.count, 0);
      el.fill.style.width = "0%";
      text(el.progressText, `0 / ${scene.demoTotal}`);
      el.card.classList.remove("is-updating", "is-ack");
      el.sparkles.replaceChildren();
    }
  }

  function renderTeacher(scene) {
    const card = $("#teacher-card");
    card.classList.remove("is-pulsing");
    setTeacher(0, scene.fullTeacherCount || 0);
    const chip = card.querySelector(".status-chip");
    if (chip) setChip(chip, "微调中", "is-tuning");
    state.demoTeacher = 0;
  }

  /* ── animation helpers ──────────────────────────────── */

  function setWaveTitle(value, mode = "") {
    const node = $("#wave-title");
    text(node, value);
    node.className = `wave-title${mode ? ` ${mode}` : ""}`;
  }

  function setWaveStats(queue, blocked, leaked) {
    text($("#stat-wave"), queue === null ? "—" : queue.code || "—");
    text($("#stat-phase"), queue ? phaseLabel(queue.phase) : "等待回放");
    text($("#stat-incoming"), queue ? String(queue.comments.length) : "0");
    text($("#stat-blocked"), String(blocked));
    text($("#stat-leaked"), String(leaked));
    const resolved = blocked + leaked;
    text($("#stat-rate"), resolved ? pct(blocked / resolved) : "—");
    text($("#stat-total"), `累计 ${state.totals.blocked} / ${state.totals.resolved}`);
  }

  function updateTeamTotals() {
    const blocked = state.totals.blocked;
    const resolved = state.totals.resolved;
    const team = Object.values(state.demoCounts).reduce((sum, value) => sum + value, 0) + state.demoTeacher;
    text($("#team-intercepted"), String(team));
    text($("#team-rate"), resolved ? `${team} / ${resolved} · ${pct(team / resolved)}` : "—");
    text($("#stat-total"), `累计 ${blocked} / ${resolved}`);
  }

  function setBlueStatus(value) {
    text($("#blue-foot-status"), value);
  }

  function spinnerBoost() {
    const wrap = $(".spinner-wrap");
    if (!wrap) return;
    wrap.classList.add("is-boosted");
    if (state.spinnerTimer) window.clearTimeout(state.spinnerTimer);
    state.spinnerTimer = window.setTimeout(() => wrap.classList.remove("is-boosted"), 1800);
  }

  function pulseTeacher() {
    const card = $("#teacher-card");
    card.classList.remove("is-pulsing");
    void card.offsetWidth;
    card.classList.add("is-pulsing");
    window.setTimeout(() => card.classList.remove("is-pulsing"), 520);
  }

  function pulseStudent(version) {
    const el = state.studentEls.get(version);
    if (!el) return;
    el.card.classList.remove("is-ack");
    void el.card.offsetWidth;
    el.card.classList.add("is-ack");
    window.setTimeout(() => el.card.classList.remove("is-ack"), 520);
  }

  function spawnSparkles(version) {
    const el = state.studentEls.get(version);
    if (!el) return;
    el.sparkles.replaceChildren();
    for (let index = 0; index < 9; index += 1) {
      const spark = document.createElement("i");
      spark.className = "spark";
      spark.style.setProperty("--angle", `${index * 40 + 8}deg`);
      spark.style.setProperty("--radius", `${42 + (index % 3) * 10}px`);
      spark.style.setProperty("--delay", `${(index % 4) * 0.035}s`);
      el.sparkles.append(spark);
    }
    window.setTimeout(() => el.sparkles.replaceChildren(), 1500);
  }

  function bumpCredit(credit) {
    if (!credit) return;
    if (credit.kind === "teacher") {
      state.demoTeacher += 1;
      tweenNumber($("#teacher-catches"), state.demoTeacher);
      pulseTeacher();
      updateTeamTotals();
      return;
    }
    const version = credit.version;
    if (!(version in state.demoCounts)) state.demoCounts[version] = 0;
    state.demoCounts[version] += 1;
    const el = state.studentEls.get(version);
    if (!el) return;
    tweenNumber(el.count, state.demoCounts[version]);
    const total = state.scene?.demoTotal || 0;
    if (total) {
      el.fill.style.width = `${Math.min(100, (state.demoCounts[version] / total) * 100)}%`;
      text(el.progressText, `${state.demoCounts[version]} / ${total}`);
    }
    pulseStudent(version);
    updateTeamTotals();
  }

  function updateStudentCounterOnly() {
    for (const [version, el] of state.studentEls.entries()) {
      const value = state.demoCounts[version] || 0;
      setCount(el.count, value);
      const total = state.scene?.demoTotal || 0;
      el.fill.style.width = total ? `${Math.min(100, (value / total) * 100)}%` : "0%";
      text(el.progressText, `${value} / ${total}`);
    }
    setTeacher(state.demoTeacher, state.scene?.fullTeacherCount || 0);
    updateTeamTotals();
  }

  function setStudentState(version, label, chipClass = "") {
    const el = state.studentEls.get(version);
    if (!el) return;
    setChip(el.chip, label, chipClass);
  }

  async function updateStudent(version, caught, token) {
    const el = state.studentEls.get(version);
    if (!el) return;
    el.card.classList.add("is-updating");
    setStudentState(version, "更新中", "is-updating");
    spinnerBoost();
    setBlueStatus(`OPD UPDATE · ${state.scene?.queues[state.activeQueue]?.code || ""} · +${caught}`);
    spawnSparkles(version);
    await wait(1080, token);
    if (token !== state.run) return;
    el.card.classList.remove("is-updating");
    const active = el.card.classList.contains("is-active");
    setStudentState(version, active ? "在线" : "归档", active ? "is-active" : "");
    setBlueStatus(active ? "ONLINE · DEFENDING" : "ARCHIVED");
  }

  async function promoteSecondStudent(token) {
    const scene = state.scene;
    if (!scene || scene.students.length < 2) return;
    const [firstVersion, secondVersion] = scene.students;
    const first = state.studentEls.get(firstVersion);
    const second = state.studentEls.get(secondVersion);
    if (!first || !second) return;
    first.card.classList.remove("is-active");
    first.card.classList.add("is-inactive");
    setStudentState(firstVersion, "归档", "");
    if (first.stateLabel) first.stateLabel.textContent = "归档";
    second.card.classList.remove("is-inactive");
    second.card.classList.add("is-active");
    second.card.classList.add("is-updating");
    setStudentState(secondVersion, "更新中", "is-updating");
    if (second.stateLabel) second.stateLabel.textContent = "在线";
    spinnerBoost();
    setBlueStatus("STUDENT V2 · ONLINE");
    spawnSparkles(secondVersion);
    await wait(1450, token);
    if (token !== state.run) return;
    second.card.classList.remove("is-updating");
    setStudentState(secondVersion, "在线", "is-active");
    setBlueStatus("ONLINE · DEFENDING");
  }

  /* ── cards ───────────────────────────────────────────── */

  function createCard(comment, queue, index) {
    const outcome = queue.outcomes[index];
    const frame = comment.models[outcome.credit?.version] || comment.models[queue.activeVersion] || comment.models[state.scene.teacherVersion] || comment.frames[0];
    const card = document.createElement("article");
    card.className = "comment-card";
    card.dataset.commentId = comment.id;
    card.dataset.index = String(index);
    card.setAttribute("aria-label", `评论 ${comment.id} · ${ruleLabel(comment.rule)}`);
    card.title = comment.rule || "社区规则";

    const top = div("card-top");
    top.append(span("card-rule", ruleLabel(comment.rule)), span("card-id", comment.id));

    const body = div("card-body");
    const mask = div("mask-lines");
    mask.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
    const bodyText = document.createElement("span");
    bodyText.className = "card-text";
    text(bodyText, comment.body || "正文未包含在回放包中。");
    body.append(mask, bodyText);

    const foot = div("card-foot");
    const p = span("card-p");
    const pValue = Number(frame?.p_yes);
    p.append(document.createTextNode("p "), document.createElement("b"));
    text(p.querySelector("b"), Number.isFinite(pValue) ? pValue.toFixed(2) : "—");
    const verdict = span("card-verdict", "待判定");
    foot.append(p, verdict);

    const shield = div("card-shield");
    shield.append(svgIcon("shield-check"));
    const alert = div("card-alert", "!");
    const scan = div("card-scan");

    card.append(top, body, foot, shield, alert, scan);
    return card;
  }

  function roleCode(credit) {
    if (!credit) return "—";
    if (credit.kind === "teacher") return "T";
    const index = state.scene?.students.indexOf(credit.version) ?? -1;
    return index >= 0 ? `S${index + 1}` : "S";
  }

  function resolveCard(card, outcome) {
    if (!card.isConnected) return;
    if (outcome.caught) {
      const code = roleCode(outcome.credit);
      card.classList.add("is-blocked");
      text(card.querySelector(".card-verdict"), outcome.credit?.kind === "teacher" ? "T 兜底" : `${code} 拦截`);
      bumpCredit(outcome.credit);
      const exitDelay = 620 / state.speed;
      const removeDelay = 1120 / state.speed;
      window.setTimeout(() => { if (card.isConnected) card.classList.add("is-leaving"); }, exitDelay);
      window.setTimeout(() => { if (card.isConnected) card.classList.add("is-removed"); }, removeDelay);
    } else {
      card.classList.add("is-leaked");
      text(card.querySelector(".card-verdict"), "漏网");
      const exitDelay = 820 / state.speed;
      const removeDelay = 1260 / state.speed;
      window.setTimeout(() => { if (card.isConnected) card.classList.add("is-leak-leaving"); }, exitDelay);
      window.setTimeout(() => { if (card.isConnected) card.classList.add("is-removed"); }, removeDelay);
    }
  }

  /* ── queue playback ──────────────────────────────────── */

  function activateQueueRow(index) {
    for (const el of state.queueEls) el.row.classList.remove("is-active");
    const el = state.queueEls[index];
    if (!el) return;
    el.row.classList.remove("is-pending");
    el.row.classList.add("is-active");
    text(el.state, "进行中");
    el.bucketBlocked = new Array(el.cellCount).fill(0);
    el.bucketLeaked = new Array(el.cellCount).fill(0);
    el.resolvedBlocked = 0;
    el.resolvedLeaked = 0;
    for (const cell of el.cells) {
      cell.className = "queue-cell is-queued";
    }
    const total = String(state.scene.queues.length).padStart(2, "0");
    text($("#queue-progress"), `${String(index + 1).padStart(2, "0")} / ${total}`);
  }

  function markQueueCell(index, commentIndex, outcome) {
    const el = state.queueEls[index];
    if (!el) return;
    const bucket = Math.min(el.cellCount - 1, Math.floor((commentIndex / el.total) * el.cellCount));
    if (outcome.caught) el.bucketBlocked[bucket] += 1;
    else el.bucketLeaked[bucket] += 1;
    const cell = el.cells[bucket];
    if (cell) {
      const blocked = el.bucketBlocked[bucket];
      const leaked = el.bucketLeaked[bucket];
      cell.className = "queue-cell";
      if (blocked && leaked) cell.classList.add("is-mixed");
      else if (blocked) cell.classList.add("is-blue");
      else if (leaked) cell.classList.add("is-red");
      else cell.classList.add("is-queued");
    }
    if (outcome.caught) el.resolvedBlocked += 1;
    else el.resolvedLeaked += 1;
    text(el.blocked, el.resolvedBlocked);
    text(el.leaked, el.resolvedLeaked);
  }

  const REVIEW_PAGE_SIZE = 10;

  function renderWaveReview(queue, blocked, leaked) {
    const review = div("wave-review");
    const head = div("review-head");
    const title = div("review-title");
    title.append(span("review-code", queue.code), span("review-main-title", `${queue.name} · 本波战果`), span("review-phase", queue.phase));
    const stats = div("review-stats");
    stats.append(span("review-blocked", `拦截 ${blocked}`), span("review-leaked", `漏网 ${leaked}`));
    head.append(title, stats);

    const wrap = div("review-table-wrap");
    const table = document.createElement("table");
    table.className = "review-table";
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const label of ["#", "规则", "评论", "正文", "p", "判定"]) {
      const th = document.createElement("th");
      text(th, label);
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = document.createElement("tbody");
    table.append(thead, tbody);
    wrap.append(table);

    const pager = div("review-pager");
    const range = span("review-range");
    const controls = div("review-pager-buttons");
    const prev = document.createElement("button");
    const next = document.createElement("button");
    const pageLabel = span("review-page-label");
    prev.type = "button";
    next.type = "button";
    prev.textContent = "‹";
    next.textContent = "›";
    prev.setAttribute("aria-label", "上一页战果");
    next.setAttribute("aria-label", "下一页战果");
    prev.addEventListener("click", () => renderReviewPage((state.review?.page || 0) - 1));
    next.addEventListener("click", () => renderReviewPage((state.review?.page || 0) + 1));
    controls.append(prev, pageLabel, next);
    pager.append(range, controls);

    review.append(head, wrap, pager);
    stage.append(review);
    state.review = { queue, tbody, range, prev, next, pageLabel, page: 0, total: queue.comments.length };
    renderReviewPage(0);
  }

  function reviewTableRow(queue, index) {
    const comment = queue.comments[index];
    const outcome = queue.outcomes[index];
    const frame = comment.models[outcome.credit?.version] || comment.models[queue.activeVersion] || comment.models[state.scene.teacherVersion] || comment.frames[0];
    const row = document.createElement("tr");
    row.className = outcome.caught ? "is-blocked" : "is-leak";

    const idx = document.createElement("td");
    idx.className = "table-index";
    text(idx, String(index + 1).padStart(2, "0"));

    const rule = document.createElement("td");
    rule.className = "table-rule";
    rule.title = comment.rule || "";
    text(rule, ruleLabel(comment.rule));

    const id = document.createElement("td");
    id.className = "table-id";
    text(id, comment.id);

    const textCell = document.createElement("td");
    textCell.className = "table-text";
    const mask = span("table-mask");
    mask.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
    const real = span("table-real", comment.body || "正文未包含在回放包中。");
    textCell.append(mask, real);

    const probability = document.createElement("td");
    probability.className = "table-p";
    const pValue = Number(frame?.p_yes);
    text(probability, Number.isFinite(pValue) ? pValue.toFixed(2) : "—");

    const verdict = document.createElement("td");
    verdict.className = `table-verdict${outcome.caught ? (outcome.credit?.kind === "teacher" ? " is-teacher" : "") : " is-leak"}`;
    if (outcome.caught) {
      verdict.append(svgIcon("shield-check"));
      verdict.append(document.createTextNode(outcome.credit?.kind === "teacher" ? "T 兜底" : `${roleCode(outcome.credit)} 拦截`));
    } else {
      verdict.append(span("review-alert", "!"), document.createTextNode("漏网"));
    }

    row.append(idx, rule, id, textCell, probability, verdict);
    return row;
  }

  function renderReviewPage(page) {
    const review = state.review;
    if (!review) return;
    const total = review.total;
    const pages = Math.max(1, Math.ceil(total / REVIEW_PAGE_SIZE));
    const current = Math.max(0, Math.min(pages - 1, page));
    review.page = current;
    const start = current * REVIEW_PAGE_SIZE;
    const end = Math.min(total, start + REVIEW_PAGE_SIZE);
    review.tbody.replaceChildren();
    for (let index = start; index < end; index += 1) {
      review.tbody.append(reviewTableRow(review.queue, index));
    }
    text(review.range, `显示 ${total ? start + 1 : 0}–${end} / ${total}`);
    text(review.pageLabel, `${current + 1} / ${pages}`);
    review.prev.disabled = current <= 0;
    review.next.disabled = current >= pages - 1;
  }

  function finalizeReview() {
    const review = stage.querySelector(".wave-review");
    if (!review) return;
    review.classList.add("is-final");
    const lastQueue = state.scene.queues[state.scene.queues.length - 1];
    text(review.querySelector(".review-code"), lastQueue ? lastQueue.code : "—");
    text(review.querySelector(".review-main-title"), `演练完成 · 第 ${state.scene.queues.length} 波留档`);
    text(review.querySelector(".review-phase"), "DEMO");
    const total = state.totals.resolved;
    text(review.querySelector(".review-blocked"), `总拦截 ${state.totals.blocked} / ${total}`);
    text(review.querySelector(".review-leaked"), `漏网 ${state.totals.leaked}`);
  }

  function finishQueue(index, queue, blocked, leaked) {
    const el = state.queueEls[index];
    if (!el) return;
    el.row.classList.remove("is-active");
    el.row.classList.add("is-complete");
    el.row.classList.toggle("is-full", leaked === 0);
    text(el.state, leaked === 0 ? "全拦截" : `漏网 ${leaked}`);
    el.badge.replaceChildren();
    el.badge.className = `queue-badge ${leaked === 0 ? "is-full" : "is-leak"}`;
    if (leaked === 0) {
      el.badge.append(svgIcon("shield-check"));
      el.badge.title = "本波全部拦截";
    } else {
      el.badge.append(document.createTextNode(`!${leaked}`));
      el.badge.title = `本波漏网 ${leaked} 条`;
    }
    text(el.blocked, blocked);
    text(el.leaked, leaked);
    setWaveTitle(leaked === 0 ? "本波全拦截" : "本波结束", leaked === 0 ? "is-blue" : "");
    const total = String(state.scene.queues.length).padStart(2, "0");
    text($("#queue-progress"), `${String(index + 1).padStart(2, "0")} / ${total}`);
  }

  function flashClearStamp() {
    clearStamp.hidden = false;
    clearStamp.classList.remove("is-visible");
    void clearStamp.offsetWidth;
    clearStamp.classList.add("is-visible");
    window.setTimeout(() => { clearStamp.hidden = true; clearStamp.classList.remove("is-visible"); }, 1300 / state.speed);
  }

  const PIPELINE_DWELL = 720;
  const PIPELINE_HOLD = 500;
  const PIPELINE_NEXT_DELAY = 80;
  const PIPELINE_EXIT = 260;
  const PIPELINE_DESKTOP_SLOTS = 12;
  const PIPELINE_MOBILE_SLOTS = 6;

  function pipelineSlotCount() {
    return window.matchMedia("(max-width: 720px)").matches ? PIPELINE_MOBILE_SLOTS : PIPELINE_DESKTOP_SLOTS;
  }

  function createPipeline(slotCount) {
    const pipeline = div("pipeline");
    const slots = [];
    for (let index = 0; index < slotCount; index += 1) {
      const slot = div("pipeline-slot");
      pipeline.append(slot);
      slots.push(slot);
    }
    stage.append(pipeline);
    return slots;
  }

  async function playQueue(index, token) {
    const queue = state.scene.queues[index];
    const n = queue.comments.length;
    state.activeQueue = index;
    activateQueueRow(index);
    setWaveStats(queue, 0, 0);
    setWaveTitle(`第 ${index + 1} 波 · ${phaseShort(queue.phase)}`);
    setBlueStatus(`DEFENDING · ${queue.code}`);
    setStudentState(queue.activeVersion, "防御中", "is-active");
    stage.classList.remove("is-incoming");
    void stage.offsetWidth;
    stage.classList.add("is-incoming");
    window.setTimeout(() => stage.classList.remove("is-incoming"), 1500 / state.speed);
    empty.classList.add("is-hidden");
    clearStage();
    clearStamp.hidden = true;

    const slotCount = Math.min(pipelineSlotCount(), n);
    const slots = createPipeline(slotCount);
    let next = slotCount;
    let completed = 0;
    let blocked = 0;
    let leaked = 0;

    async function lifecycle(commentIndex, slot) {
      if (token !== state.run) return;
      const card = createCard(queue.comments[commentIndex], queue, commentIndex);
      slot.append(card);
      if (!(await wait(PIPELINE_DWELL, token))) return;

      const outcome = queue.outcomes[commentIndex];
      resolveCard(card, outcome);
      state.totals.resolved += 1;
      if (outcome.caught) {
        blocked += 1;
        state.totals.blocked += 1;
      } else {
        leaked += 1;
        state.totals.leaked += 1;
      }
      markQueueCell(index, commentIndex, outcome);
      setWaveStats(queue, blocked, leaked);
      updateTeamTotals();

      if (!(await wait(PIPELINE_HOLD, token))) return;
      card.classList.add("is-pipeline-exit");
      if (next < n) {
        const nextIndex = next;
        next += 1;
        (async () => {
          if (!(await wait(PIPELINE_NEXT_DELAY, token))) return;
          lifecycle(nextIndex, slot);
        })();
      }
      if (!(await wait(PIPELINE_EXIT, token))) return;
      if (card.isConnected) card.remove();
      completed += 1;
    }

    for (let slotIndex = 0; slotIndex < slotCount; slotIndex += 1) {
      if (token !== state.run) return false;
      lifecycle(slotIndex, slots[slotIndex]);
      if (!(await wait(42, token))) return false;
    }

    while (completed < n) {
      if (token !== state.run) return false;
      if (!(await wait(65, token))) return false;
    }

    finishQueue(index, queue, blocked, leaked);
    if (leaked === 0) {
      flashClearStamp();
      if (!(await wait(1400, token))) return false;
    } else if (!(await wait(180, token))) {
      return false;
    }
    clearStage();
    renderWaveReview(queue, blocked, leaked);
    await updateStudent(queue.activeVersion, blocked, token);
    if (!(await wait(2200, token))) return false;
    return token === state.run;
  }

  async function runQueues(token) {
    const scene = state.scene;
    if (!scene) return;
    for (let index = 0; index < scene.queues.length; index += 1) {
      if (token !== state.run) return;
      const finished = await playQueue(index, token);
      if (!finished) return;
      if (index === 1 && scene.students.length > 1) {
        if (!(await wait(420, token))) return;
        await promoteSecondStudent(token);
      }
    }
    if (token !== state.run) return;
    finishRun();
  }

  function finishRun() {
    state.running = false;
    state.completed = true;
    state.paused = false;
    clearStamp.hidden = true;
    setBlueStatus("EXERCISE COMPLETE");
    setWaveTitle("演练完成", "is-gold");
    setPlayButton("restart");
    const total = state.totals.resolved;
    const blocked = state.totals.blocked;
    const leaked = state.totals.leaked;
    text($("#stat-wave"), "ALL");
    text($("#stat-phase"), `${state.scene.queues.length} 波总览`);
    text($("#stat-incoming"), String(total));
    text($("#stat-blocked"), String(blocked));
    text($("#stat-leaked"), String(leaked));
    text($("#stat-rate"), total ? pct(blocked / total) : "—");
    text($("#stat-total"), `累计 ${blocked} / ${total}`);
    text($("#stat-incoming-note"), `${state.scene.queues.length} 波合计`);
    text($("#stat-blocked-note"), "共拦截");
    text($("#stat-leaked-note"), "共漏网");
    const review = stage.querySelector(".wave-review");
    if (review) {
      finalizeReview();
    } else {
      empty.classList.remove("is-hidden");
      const title = empty.querySelector("strong");
      const copy = empty.querySelector("p");
      text(title, "演练完成");
      text(copy, `${state.scene.queues.length} 波 · 拦截 ${blocked} / ${total} · 漏网 ${leaked}`);
    }
    const use = playButton.querySelector("use");
    setUse(use, "restart");
    text(playButton.querySelector("span"), "重播");
    playButton.disabled = false;
    restartButton.disabled = false;
  }

  function startArena() {
    if (!state.scene || !state.scene.queues.length) return;
    state.run += 1;
    const token = state.run;
    state.started = true;
    state.paused = false;
    state.running = true;
    const spinner = $(".spinner-wrap");
    if (spinner) spinner.classList.remove("is-boosted");
    state.completed = false;
    state.activeQueue = -1;
    state.totals = { blocked: 0, leaked: 0, resolved: 0 };
    state.demoCounts = {};
    for (const version of state.scene.students) state.demoCounts[version] = 0;
    state.demoTeacher = 0;
    clearStamp.hidden = true;
    clearStage();
    empty.classList.add("is-hidden");
    $("#stat-rate").textContent = "—";
    $("#stat-total").textContent = "累计 0 / 0";
    $("#stat-blocked").textContent = "0";
    $("#stat-leaked").textContent = "0";
    $("#stat-incoming").textContent = "0";
    $("#stat-wave").textContent = "—";
    $("#stat-phase").textContent = "等待回放";
    $("#stat-incoming-note").textContent = "本波评论";
    $("#stat-blocked-note").textContent = "本波";
    $("#stat-leaked-note").textContent = "本波";
    setWaveTitle("等待攻击");
    setBlueStatus("STANDBY");
    text($("#team-intercepted"), "0");
    text($("#team-rate"), "—");
    for (const el of state.queueEls) {
      el.row.className = "queue-row is-pending";
      el.row.removeAttribute("style");
      text(el.state, "待命");
      for (const cell of el.cells) cell.className = "queue-cell is-pending";
      el.badge.className = "queue-badge is-pending";
      el.badge.replaceChildren(svgIcon("shield"));
      text(el.blocked, "0");
      text(el.leaked, "0");
    }
    const total = String(state.scene.queues.length).padStart(2, "0");
    text($("#queue-progress"), `00 / ${total}`);
    renderStudents(state.scene);
    renderTeacher(state.scene);
    resetStudentCounts(state.scene);
    updateStudentCounterOnly();
    setPlayButton("pause");
    playButton.disabled = false;
    restartButton.disabled = false;
    runQueues(token).catch((error) => {
      console.error(error);
      setBlueStatus("PAUSED · ERROR");
    });
  }

  /* ── ledger / metrics / evidence ─────────────────────── */

  function renderLedger(scene) {
    const body = $("#ledger-body");
    body.replaceChildren();
    if (!scene.queues.length) {
      body.append(div("ledger-empty", "回放包中没有可用的演示队列。"));
      text($("#ledger-hint"), "—");
      return;
    }
    const table = document.createElement("table");
    table.className = "ledger-table";
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const label of ["波次", "评论", "规则", "学生 v1", "学生 v2", "教师", "本波结果"]) {
      const th = document.createElement("th");
      text(th, label);
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = document.createElement("tbody");
    let rows = 0;
    for (const queue of scene.queues) {
      for (const [index, group] of queue.comments.entries()) {
        const outcome = queue.outcomes[index];
        const tr = document.createElement("tr");
        const queueCell = document.createElement("td");
        queueCell.className = "queue-tag";
        text(queueCell, queue.code);
        const commentCell = document.createElement("td");
        commentCell.className = "cell-comment";
        text(commentCell, group.id);
        const ruleCell = document.createElement("td");
        ruleCell.className = "cell-rule";
        ruleCell.title = group.rule || "";
        text(ruleCell, ruleLabel(group.rule));
        tr.append(queueCell, commentCell, ruleCell);

        for (const version of [scene.students[0], scene.students[1]]) {
          const cell = document.createElement("td");
          cell.className = "cell-decision";
          const frame = version ? group.models[version] : null;
          if (frame) {
            const caught = isCaught(frame);
            const main = document.createElement("span");
            main.className = caught ? "is-intercept" : "is-allow";
            text(main, caught ? "拦截" : "放行");
            const small = document.createElement("small");
            text(small, `p ${Number(frame.p_yes).toFixed(2)}`);
            cell.append(main, small);
          } else {
            text(cell, "—");
          }
          tr.append(cell);
        }

        const teacherCell = document.createElement("td");
        teacherCell.className = "cell-decision";
        const teacherFrame = scene.teacherVersion ? group.models[scene.teacherVersion] : null;
        if (teacherFrame) {
          const caught = isCaught(teacherFrame);
          const main = document.createElement("span");
          main.className = caught ? "is-intercept" : "is-allow";
          text(main, caught ? "拦截" : "放行");
          const small = document.createElement("small");
          text(small, `p ${Number(teacherFrame.p_yes).toFixed(2)}`);
          teacherCell.append(main, small);
        } else {
          text(teacherCell, "—");
        }
        tr.append(teacherCell);

        const resultCell = document.createElement("td");
        resultCell.className = "cell-result";
        if (!outcome.caught) {
          resultCell.classList.add("result-leak");
          text(resultCell, "! 漏网");
        } else if (outcome.credit?.kind === "teacher") {
          resultCell.classList.add("result-teacher");
          text(resultCell, "T 兜底");
        } else {
          resultCell.classList.add("result-blocked");
          text(resultCell, `${roleCode(outcome.credit)} 拦截`);
        }
        tr.append(resultCell);
        tbody.append(tr);
        rows += 1;
      }
    }
    table.append(thead, tbody);
    body.append(table);
    text($("#ledger-hint"), `${rows} 条演示样本 · v1 / v2 / 教师对照`);
  }

  function flattenNumbers(value, prefix = "", output = []) {
    if (typeof value === "number" && Number.isFinite(value)) {
      output.push({ name: prefix || "value", value });
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      for (const [key, child] of Object.entries(value)) {
        flattenNumbers(child, prefix ? `${prefix}.${key}` : key, output);
      }
    }
    return output;
  }

  function renderMetrics(snapshot) {
    const grid = $("#metrics-grid");
    grid.replaceChildren();
    const metrics = [];
    for (const [source, value] of Object.entries(snapshot?.metrics || {})) {
      for (const metric of flattenNumbers(value)) metrics.push({ ...metric, source });
    }
    if (!metrics.length) {
      grid.append(div("metrics-empty", "这个运行包没有可显示的数值指标。"));
      return;
    }
    const rank = (metric) => {
      const index = PRIORITY_METRICS.indexOf(`${metric.source}.${metric.name}`);
      return index < 0 ? 999 : index;
    };
    metrics.sort((left, right) => rank(left) - rank(right) || `${left.source}.${left.name}`.localeCompare(`${right.source}.${right.name}`));
    for (const metric of metrics.slice(0, 12)) {
      const card = div("metric-card");
      const name = div("metric-name");
      const key = `${metric.source}.${metric.name}`;
      text(name, METRIC_LABELS[key] || metric.name.replaceAll(".", " · "));
      name.title = key;
      const value = document.createElement("strong");
      value.className = "metric-value";
      text(value, formatNumber(metric.value));
      const source = div("metric-source");
      text(source, metric.source);
      card.append(name, value, source);
      grid.append(card);
    }
  }

  function renderPhaseCounts() {
    const container = $("#phase-counts");
    container.replaceChildren();
    if (!state.groups.length) {
      container.append(div("phase-row", "暂无阶段数据"));
      return;
    }
    const counts = { P1: 0, P2: 0, P2_pool: 0, P3: 0 };
    for (const group of state.groups) {
      if (Object.hasOwn(counts, group.phase)) counts[group.phase] += 1;
    }
    for (const phase of ["P1", "P2", "P2_pool", "P3"]) {
      const row = div(`phase-row ${phase === "P2_pool" ? "is-red" : "is-blue"}`);
      const mark = document.createElement("i");
      const label = document.createElement("span");
      text(label, phaseLabel(phase));
      const count = document.createElement("b");
      text(count, `${counts[phase]} 条`);
      row.append(mark, label, count);
      container.append(row);
    }
  }

  /* ── load / events ───────────────────────────────────── */

  function showReady(snapshot) {
    state.snapshot = snapshot;
    state.groups = groupFrames(snapshot.frames || []);
    setPackageStatus(snapshot);
    renderMetrics(snapshot);
    renderPhaseCounts();
    if (!state.groups.length) {
      setUnavailable("回放包已通过校验，但没有评论记录。");
      return;
    }
    state.scene = buildScene(state.groups);
    if (!state.scene.queues.length) {
      setUnavailable("回放包中没有可用的演示队列。");
      return;
    }
    renderQueueList(state.scene);
    renderStudents(state.scene);
    renderTeacher(state.scene);
    renderLedger(state.scene);
    resetStudentCounts(state.scene);
    setTeacher(0, state.scene.fullTeacherCount);
    updateStudentCounterOnly();
    text($("#team-intercepted"), "0");
    text($("#team-rate"), "—");
    empty.classList.remove("is-hidden");
    const title = empty.querySelector("strong");
    const copy = empty.querySelector("p");
    text(title, "攻击尚未开始");
    text(copy, "载入已验证的回放包后，评论会按波次涌入。");
    text($("#ledger-hint"), `${state.scene.demoTotal} 条演示样本 · v1 / v2 / 教师对照`);
    text($("#arena-caption"), `演示队列从已验证回放中抽样编排；拦截 = collapse/remove；全量指标见「运行证据」。`);
    setControls(true, false);
    setPlayButton("pause");
    state.started = false;
    window.setTimeout(() => {
      if (!state.started && state.scene && state.scene.queues.length) startArena();
    }, 700);
  }

  function initUnavailable(message = "正在等待回放数据…") {
    state.snapshot = { status: "waiting", message, frames: [], metrics: {} };
    setPackageStatus(state.snapshot);
    setUnavailable(message);
    renderMetrics(state.snapshot);
    renderPhaseCounts();
  }

  async function loadReplay() {
    try {
      const response = await fetch("/api/replay", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const snapshot = await response.json();
      state.snapshot = snapshot;
      setPackageStatus(snapshot);
      if (snapshot.status === "ready") {
        showReady(snapshot);
      } else {
        setUnavailable(snapshot.message || "回放包尚未就绪。");
      }
    } catch (error) {
      state.snapshot = { status: "waiting", message: "回放服务不可用。", frames: [], metrics: {} };
      setPackageStatus(state.snapshot);
      setUnavailable("回放服务暂时不可用，请确认本地 Rust 应用正在运行。");
    }
  }

  playButton.addEventListener("click", () => {
    if (!state.scene) return;
    if (state.completed) {
      startArena();
      return;
    }
    if (!state.running) {
      startArena();
      return;
    }
    state.paused = !state.paused;
    setPlayButton();
    setBlueStatus(state.paused ? "PAUSED" : `DEFENDING · ${state.scene.queues[state.activeQueue]?.code || ""}`);
  });

  restartButton.addEventListener("click", () => {
    if (!state.scene) return;
    startArena();
  });

  $$(".speed-group button").forEach((button) => {
    button.addEventListener("click", () => {
      state.speed = Number(button.dataset.speed) || 1;
      $$(".speed-group button").forEach((item) => item.classList.toggle("is-active", item === button));
    });
  });

  $("#mask-toggle").addEventListener("click", () => {
    state.reveal = !state.reveal;
    stage.classList.toggle("is-revealed", state.reveal);
    const button = $("#mask-toggle");
    button.setAttribute("aria-pressed", String(state.reveal));
    setUse(button.querySelector("use"), state.reveal ? "eye" : "eye-off");
    text(button.querySelector("span"), state.reveal ? "正文可见" : "正文已遮蔽");
  });

  document.addEventListener("keydown", (event) => {
    if (event.target.closest?.("button, summary, input, textarea, a")) return;
    if (event.code === "Space" && state.scene) {
      event.preventDefault();
      playButton.click();
    }
  });

  initUnavailable();
  loadReplay();
})();
