(() => {
  const CHECK_SVG =
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M2.5 6.2 5 8.6 9.5 3.5" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  const state = {
    page: "home",
    data: null,
    poll: null,
    commissionsAllChecked: false,
  };

  function qs(sel, root) {
    return (root || document).querySelector(sel);
  }

  function hasApi() {
    return !!(window.pywebview && window.pywebview.api && window.pywebview.api.get_state);
  }

  async function fetchState() {
    if (window.__PREVIEW_STATE__) {
      return window.__PREVIEW_STATE__;
    }
    if (hasApi()) {
      return window.pywebview.api.get_state();
    }
    return fallbackState();
  }

  async function call(name, ...args) {
    if (hasApi() && typeof window.pywebview.api[name] === "function") {
      return window.pywebview.api[name](...args);
    }
    return state.data;
  }

  function fallbackState() {
    return {
      date: "",
      run_status: "idle",
      run_status_label: "待机",
      hero_title: "还没开始做日常",
      hero_desc: "界面还没有连上后台。请用 python main.py --ui 打开窗口。",
      commission_done: 0,
      commission_cap: 6,
      shop: {
        id: "shop",
        name: "购买商品",
        place: "任意一座城的金币商店",
        goods: ["可疑的果汁", "翡翠之梦", "魔铁矿"],
        checked: true,
        status: "todo",
        status_label: "待执行",
      },
      pudding: {
        id: "pudding_ticket",
        name: "兑换布丁挑战券",
        place: "图3 北赛拉姆 3-B",
        goods: ["布丁挑战券"],
        checked: true,
        status: "todo",
        status_label: "待执行",
      },
      seram_star_coin: {
        id: "seram_star_coin",
        name: "购买赛拉姆之星硬币",
        place: "图3 北赛拉姆 赛拉姆之星",
        goods: ["赛拉姆之星硬币"],
        checked: true,
        status: "todo",
        status_label: "待执行",
      },
      egg_hatch: {
        id: "egg_hatch",
        name: "自助孵蛋",
        place: "任意一座城的农场 · 培育室",
        checked: true,
        status: "todo",
        status_label: "待执行",
      },
      groups: [],
      weeklies: [],
      logs: [],
      hint: "只执行已勾选的任务",
      game: {
        online: false,
        label: "模拟器未检查",
        detail: "界面还没有连上后台。",
      },
    };
  }

  function showPage(name) {
    state.page = name;
    document.querySelectorAll(".page").forEach((el) => {
      el.classList.toggle("active", el.id === "page-" + name);
    });
    document.querySelectorAll(".nav-item").forEach((el) => {
      el.classList.toggle("active", el.getAttribute("data-page") === name);
    });
  }

  function pillClass(status) {
    if (status === "running") return "pill running";
    if (status === "paused") return "pill paused";
    return "pill idle";
  }

  function runDesc(data) {
    if (data.run_status === "running") return "正在执行已勾选的任务。";
    if (data.run_status === "paused") return "已暂停。再点一键开始会从当前进度继续或重新开一轮。";
    if (data.pending_claim) return "有已做完、还没领奖的委托。";
    return "尚未开始自动任务。";
  }

  function statusBadge(item) {
    const cls = item.status || "todo";
    const label = item.status_label || "待执行";
    return `<span class="status ${cls}">${escapeHtml(label)}</span>`;
  }

  function checkButton(item) {
    const on = item.checked ? "on" : "";
    return `<button type="button" class="check ${on}" data-id="${escapeHtml(item.id)}" aria-pressed="${item.checked ? "true" : "false"}" title="勾选或取消">${CHECK_SVG}</button>`;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderShop(shop) {
    const goods = (shop.goods || []).map((name) => `<b>${escapeHtml(name)}</b>`).join("、");
    qs("#shop-card").innerHTML =
      `<div class="row">${checkButton(shop)}<div class="meta"><div class="name">${escapeHtml(shop.name)}</div><div class="place">${escapeHtml(shop.place || "")}</div></div>${statusBadge(shop)}</div>` +
      `<div class="goods">当前会买：${goods}</div>`;
  }

  function renderPudding(pudding) {
    if (!pudding) return;
    qs("#pudding-card").innerHTML =
      `<div class="row">${checkButton(pudding)}<div class="meta"><div class="name">${escapeHtml(pudding.name)}</div><div class="place">${escapeHtml(pudding.place || "")}</div></div>${statusBadge(pudding)}</div>` +
      `<div class="goods">北赛拉姆 3-B → 兑换 → 前 4 行各兑一次</div>`;
  }

  function renderSeramStarCoin(item) {
    if (!item) return;
    qs("#seram-star-card").innerHTML =
      `<div class="row">${checkButton(item)}<div class="meta"><div class="name">${escapeHtml(item.name)}</div><div class="place">${escapeHtml(item.place || "")}</div></div>${statusBadge(item)}</div>` +
      `<div class="goods">北赛拉姆地图划到最右 → 赛拉姆之星 → 硬币「+」→ 买到买空</div>`;
  }

  function renderChallenge(data) {
    const item = data.challenge;
    if (!item) return;
    // 每 500ms 的轮询会重画这张卡，会把正在展开的城下拉框换掉：选城时先不重画。
    if (document.activeElement && document.activeElement.id === "challenge-city-select") {
      return;
    }
    const disabled = data.run_status === "running";
    qs("#challenge-card").innerHTML =
      `<div class="row">${checkButton(item)}<div class="meta"><div class="name">${escapeHtml(item.name)}</div><div class="place">${escapeHtml(item.place || "")}</div></div>${statusBadge(item)}</div>` +
      `<div class="goods">${challengeCitySelect(data, item, disabled)}` +
      `<span class="challenge-hint">协会 → 挑战赛 → 开始匹配；剩余 0 就离开</span></div>`;
    const select = qs("#challenge-city-select");
    if (select && !disabled) {
      select.addEventListener("change", async () => {
        const next = await call("set_challenge_city", select.value);
        if (next) render(next);
      });
    }
  }

  const EXPLORE_TEAM_NAMES = ["A", "B", "C"];

  function renderExplore(data) {
    const explore = data.explore;
    const box = qs("#explore-rows");
    if (!explore || !box) return;
    // 按钮状态先更新：下拉框有焦点时下面的 return 会跳过重画，不能连状态一起跳过。
    const exploreStart = qs("#btn-explore-start");
    const exploreStop = qs("#btn-explore-stop");
    const exploreRunning = data.run_status === "running";
    if (exploreStart) {
      exploreStart.disabled = exploreRunning;
      exploreStart.classList.toggle("is-running", exploreRunning);
      exploreStart.textContent = exploreRunning ? "运行中…" : "开始探索队";
    }
    if (exploreStop) {
      exploreStop.disabled = !exploreRunning;
      exploreStop.classList.toggle("enabled", exploreRunning);
    }
    const explorePill = qs("#explore-pill");
    if (explorePill) {
      const label = exploreRunning ? "运行中" : data.run_status === "paused" ? "已暂停" : "待机";
      explorePill.className = pillClass(data.run_status);
      const span = explorePill.querySelector(".label");
      if (span) span.textContent = label;
    }
    const mode = explore.mode === "custom" ? "custom" : "general";
    document.querySelectorAll(".explore-mode-btn").forEach((btn) => {
      const active = btn.getAttribute("data-mode") === mode;
      btn.classList.toggle("active", active);
      btn.disabled = exploreRunning;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    const title = qs("#explore-card-title");
    if (title) title.textContent = mode === "custom" ? "自选探索队" : "通用探索队";
    const generalHint = qs("#explore-general-hint");
    if (generalHint) generalHint.hidden = mode === "custom";
    const customHint = qs("#explore-custom-hint");
    if (customHint) customHint.hidden = mode !== "custom";
    const roundsRow = qs("#explore-custom-rounds");
    const roundsInput = qs("#explore-custom-rounds-input");
    if (roundsRow) roundsRow.hidden = mode !== "custom";
    // 500ms 轮询会重画：下拉框正展开或轮数框正在输入时先不重画，别覆盖用户输入。
    const active = document.activeElement;
    if (
      active &&
      active.id &&
      (active.id.indexOf("explore-team-select-") === 0 ||
        active.id === "explore-custom-rounds-input")
    ) {
      return;
    }
    const customRounds = Number(explore.custom_rounds);
    const rounds = Number.isFinite(customRounds) && customRounds >= 1 ? customRounds : 1;
    if (roundsInput) {
      roundsInput.value = String(rounds);
      roundsInput.disabled = exploreRunning;
      roundsInput.onchange = async () => {
        const next = parseInt(roundsInput.value, 10);
        if (!Number.isFinite(next) || next < 1) {
          roundsInput.value = String(rounds);
          return;
        }
        const data = await call("set_explore_custom_rounds", next);
        if (data) render(data);
        else roundsInput.value = String(rounds);
      };
    }
    const options = (mode === "custom" ? explore.custom_options : explore.options) || [];
    const teams = (mode === "custom" ? explore.custom_teams : explore.teams) || {};
    const setter = mode === "custom" ? "set_explore_custom_team" : "set_explore_team";
    box.innerHTML = EXPLORE_TEAM_NAMES.map((name) => {
      const current = teams[name] || "不派";
      const opts = options
        .map(
          (value) =>
            `<option value="${escapeHtml(value)}"${value === current ? " selected" : ""}>${escapeHtml(value)}</option>`
        )
        .join("");
      return (
        `<div class="explore-row"><span class="explore-team">小队${name}</span>` +
        `<select class="explore-select" id="explore-team-select-${name}">${opts}</select></div>`
      );
    }).join("");
    EXPLORE_TEAM_NAMES.forEach((name) => {
      const select = qs("#explore-team-select-" + name);
      if (!select) return;
      select.addEventListener("change", async () => {
        const next = await call(setter, name, select.value);
        if (next) render(next);
        else refresh();
      });
    });
  }

  function renderSweep(sweep) {
    if (!sweep) return;
    const disabled = state.data && state.data.run_status === "running";
    const count = sweep.count == null ? 10 : sweep.count;
    qs("#sweep-card").innerHTML =
      `<div class="row">${checkButton(sweep)}<div class="meta"><div class="name">${escapeHtml(sweep.name)}</div><div class="place">${escapeHtml(sweep.place || "")}</div></div>${statusBadge(sweep)}</div>` +
      `<div class="goods">选中「完全探索」后点「扫荡」，只扫 2-11-3；不点「进入」「战阵」。` +
      `<label class="sweep-count">扫荡次数` +
      `<input type="number" id="sweep-count-input" min="1" step="1" value="${Number(count)}"` +
      `${disabled ? " disabled" : ""} /> 次</label></div>`;
    const input = qs("#sweep-count-input");
    if (input && !disabled) {
      input.addEventListener("change", async () => {
        const next = parseInt(input.value, 10);
        if (!Number.isFinite(next) || next < 1) {
          input.value = String(count);
          return;
        }
        const data = await call("set_sweep_2_11_3_count", next);
        if (data) render(data);
        else input.value = String(count);
      });
    }
  }

  function commissionItems(groups) {
    const out = [];
    (groups || []).forEach((group) => {
      (group.items || []).forEach((item) => out.push(item));
    });
    return out;
  }

  function renderCommissionToggle(groups) {
    const items = commissionItems(groups);
    const allChecked = items.length > 0 && items.every((item) => item.checked);
    state.commissionsAllChecked = allChecked;
    qs("#btn-commission-toggle").textContent = allChecked ? "取消全选" : "全选";
  }

  function renderDaily(data) {
    qs("#daily-sub").textContent =
      `委托进度 ${data.commission_done}/${data.commission_cap} · 绿色已完成表示已经领到奖励`;
    renderShop(data.shop);
    renderPudding(data.pudding);
    renderSeramStarCoin(data.seram_star_coin);
    renderChallenge(data);
    renderSweep(data.sweep_2_11_3);
    renderCommissionToggle(data.groups);
    const parts = (data.groups || []).map((group) => {
      const rows = (group.items || [])
        .map(
          (item) =>
            `<div class="row">${checkButton(item)}<div class="meta"><div class="name">${escapeHtml(item.name)}</div><div class="place">${escapeHtml(item.place || "")}</div></div>${statusBadge(item)}</div>`
        )
        .join("");
      return `<section class="group"><h2>${escapeHtml(group.tier)}</h2><div class="list">${rows}</div></section>`;
    });
    parts.push(`<div class="more">后续日常任务会加在对应分组里</div>`);
    qs("#daily-scroll").innerHTML = parts.join("");
  }

  function challengeCitySelect(data, item, disabled) {
    if (item.id !== "weekly_challenge") return "";
    const current = data.challenge_city || "王城莉莉托斯";
    const cities = data.challenge_cities || [];
    const options = cities
      .map((name) => `<option value="${escapeHtml(name)}"${name === current ? " selected" : ""}>${escapeHtml(name)}</option>`)
      .join("");
    return `<label class="challenge-city">挑战赛城${
      `<select id="challenge-city-select"${disabled ? " disabled" : ""}>${options}</select>`
    }</label>`;
  }

  function renderEvent(data) {
    const pill = qs("#event-pill");
    if (pill) {
      pill.className = pillClass(data.run_status);
      pill.querySelector(".label").textContent = data.run_status_label;
    }
    const cards = (data.events || []).map((item) => {
      return `<div class="weekly-card">
        <div class="top"><h3>${escapeHtml(item.name)}</h3>${checkButton(item, item.implemented === false)}</div>
        <p>${escapeHtml(item.note || "")}</p>
        <div class="bottom">${statusBadge(item)}</div>
      </div>`;
    });
    if (!cards.length) cards.push(`<div class="placeholder wide">还没有已接入的活动</div>`);
    qs("#event-grid").innerHTML = cards.join("");
    const eventStart = qs("#btn-event-start");
    const eventStop = qs("#btn-event-stop");
    const running = data.run_status === "running";
    eventStart.disabled = running;
    eventStart.classList.toggle("is-running", running);
    eventStart.textContent = running ? "运行中…" : "开始活动";
    eventStop.disabled = !running;
    eventStop.classList.toggle("enabled", running);
  }

  function renderWeekly(data) {
    const pill = qs("#weekly-pill");
    pill.className = pillClass(data.run_status);
    pill.querySelector(".label").textContent = data.run_status_label;
    const disabled = data.run_status === "running";
    const cards = (data.weeklies || []).map((item) => {
      return `<div class="weekly-card">
        <div class="top"><h3>${escapeHtml(item.name)}</h3>${checkButton(item)}</div>
        <p>每周可独立启用。现在没有难度、次数或队伍设置。</p>
        <div class="bottom">${statusBadge(item)}</div>
      </div>`;
    });
    cards.push(`<div class="placeholder wide">后续周常任务会加在这里</div>`);
    qs("#weekly-grid").innerHTML = cards.join("");
  }

  function renderHome(data) {
    qs("#home-date").textContent = data.date || "";
    const pill = qs("#home-pill");
    pill.className = pillClass(data.run_status);
    pill.querySelector(".label").textContent = data.run_status_label;
    const cap = data.commission_cap || 6;
    const done = data.commission_done || 0;
    qs("#home-progress").textContent = `${done}/${cap}`;
    const deg = cap ? Math.min(360, (done / cap) * 360) : 0;
    qs("#home-ring").style.setProperty("--progress", String(deg));
    qs("#home-title").textContent = data.hero_title || "还没开始做日常";
    qs("#home-desc").textContent = data.hero_desc || "";
    qs("#home-shop-status").textContent = data.shop ? data.shop.status_label : "待执行";
    qs("#home-pudding-status").textContent = data.pudding ? data.pudding.status_label : "待执行";
    qs("#home-seram-star-status").textContent = data.seram_star_coin
      ? data.seram_star_coin.status_label
      : "待执行";
    qs("#home-sweep-status").textContent = data.sweep_2_11_3
      ? data.sweep_2_11_3.status_label
      : "待执行";
    qs("#home-comm-status").textContent = `${done}/${cap}`;
    qs("#home-weeklies").innerHTML = (data.weeklies || [])
      .map(
        (item) =>
          `<div class="mini-row"><span>${escapeHtml(item.name)}</span><span class="st">${escapeHtml(item.status_label)}</span></div>`
      )
      .join("");
    qs("#home-run-big").textContent = data.run_status_label;
    qs("#home-run-desc").textContent = runDesc(data);
    const game = data.game || {};
    const gameEl = qs("#home-game-status");
    const gameLabel = game.label || "模拟器未检查";
    const gameDetail = game.detail || "";
    gameEl.querySelector(".game-label").textContent = gameLabel;
    gameEl.title = gameDetail;
    gameEl.classList.remove("online", "offline", "checking");
    if (game.online) gameEl.classList.add("online");
    else if (gameLabel.indexOf("检查") >= 0) gameEl.classList.add("checking");
    else gameEl.classList.add("offline");
    const detailEl = qs("#home-game-detail");
    if (detailEl) detailEl.textContent = gameDetail || "请先打开 MuMu 并进入游戏。";
    const start = qs("#btn-start");
    const pause = qs("#btn-pause");
    const stop = qs("#btn-stop");
    const running = data.run_status === "running";
    const paused = data.run_status === "paused";
    start.disabled = running;
    start.classList.toggle("is-running", running);
    start.textContent = running ? "运行中…" : "一键开始";
    pause.disabled = !running;
    pause.classList.toggle("enabled", running);
    // 「停止」：运行中、已暂停都能点；待机灰掉。
    if (stop) {
      stop.disabled = !(running || paused);
      stop.classList.toggle("enabled", running || paused);
    }
  }

  function renderLogs(data) {
    const box = qs("#logs-card");
    const logs = data.logs || [];
    if (!logs.length) {
      box.innerHTML = `<div class="logs-empty">还没有运行记录。</div>`;
      return;
    }
    box.innerHTML =
      `<div class="log-list">` +
      logs
        .map((row) => {
          const tag = row.sample ? `<span class="sample-tag">示例</span>` : "";
          return `<div class="log-row"><div class="time">${escapeHtml(row.time)}</div><div class="task">${escapeHtml(row.task)}</div><div><span class="status ${statusClassFromLabel(row.status)}">${escapeHtml(row.status)}</span></div><div class="result">${tag}${escapeHtml(row.result)}</div></div>`;
        })
        .join("") +
      `</div>`;
  }

  function statusClassFromLabel(label) {
    const map = {
      待执行: "todo",
      正在执行: "running",
      待领取: "claim",
      已完成: "done",
      失败: "failed",
      已跳过: "skipped",
      今日未出现: "absent",
      已暂停: "paused",
      尚未接入: "unavailable",
      待机: "todo",
    };
    return map[label] || "todo";
  }

  function formatSize(bytes) {
    const n = Number(bytes) || 0;
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    if (n < 1024 * 1024 * 1024) return (n / 1024 / 1024).toFixed(1) + " MB";
    return (n / 1024 / 1024 / 1024).toFixed(2) + " GB";
  }

  const CLEAN_NAMES = { replay: "回放截图", ui_run: "运行文字日志", find_live: "找点实测截图" };

  function cleanupRunning() {
    return !!(state.data && state.data.run_status === "running");
  }

  function setCleanupNote(text, kind) {
    const el = qs("#cleanup-note");
    el.textContent = text;
    el.className = "cleanup-note" + (kind ? " " + kind : "");
  }

  function updateCleanupButton() {
    const btn = qs("#btn-cleanup");
    const picked = document.querySelectorAll("#cleanup-card input[data-cat]:checked").length;
    const running = cleanupRunning();
    btn.disabled = running || picked === 0;
    btn.classList.toggle("enabled", !btn.disabled);
    btn.title = running ? "程序正在跑日常，暂时不能删除" : "";
  }

  function renderCleanupInfo(info) {
    Object.keys(CLEAN_NAMES).forEach((cat) => {
      const row = (info && info[cat]) || { count: 0, bytes: 0 };
      const text = row.count ? formatSize(row.bytes) : "无";
      const el = qs("#size-" + cat);
      el.textContent = text;
      el.title = cat === "ui_run" ? "" : row.count + " 项";
    });
  }

  async function refreshCleanup() {
    if (!hasApi() || typeof window.pywebview.api.get_cleanup_info !== "function") return;
    try {
      renderCleanupInfo(await window.pywebview.api.get_cleanup_info());
    } catch (err) {
      console.error(err);
    }
  }

  async function onCleanup() {
    if (cleanupRunning()) {
      setCleanupNote("程序正在跑日常，暂时不能删除。", "error");
      return;
    }
    const cats = Array.from(document.querySelectorAll("#cleanup-card input[data-cat]:checked")).map((el) =>
      el.getAttribute("data-cat")
    );
    if (!cats.length) return;
    let keep = null;
    let replayText = "回放截图（全部删除）";
    if (cats.indexOf("replay") >= 0 && qs("#clean-replay-mode").value === "keep") {
      const n = parseInt(qs("#clean-replay-keep").value, 10);
      keep = Number.isFinite(n) && n >= 0 ? n : 3;
      replayText = `回放截图（只留最近 ${keep} 次）`;
    }
    const names = cats.map((c) => (c === "replay" ? replayText : CLEAN_NAMES[c]));
    if (!window.confirm("确定删除下面这些日志吗？删除后不能恢复。\n\n" + names.join("\n"))) return;
    if (!hasApi() || typeof window.pywebview.api.run_cleanup !== "function") {
      setCleanupNote("界面还没有连上后台，无法删除。", "error");
      return;
    }
    const btn = qs("#btn-cleanup");
    btn.disabled = true;
    try {
      const res = await window.pywebview.api.run_cleanup(cats, keep);
      renderCleanupInfo(res.info);
      if (res.ok) setCleanupNote("已删除所选日志。", "ok");
      else setCleanupNote(res.error || "删除失败。", "error");
    } catch (err) {
      console.error(err);
      setCleanupNote("删除失败：" + err, "error");
    }
    updateCleanupButton();
  }

  function bindCleanup() {
    const mode = qs("#clean-replay-mode");
    const keep = qs("#clean-replay-keep");
    mode.addEventListener("change", () => {
      keep.disabled = mode.value !== "keep";
    });
    document.querySelectorAll("#cleanup-card input[data-cat]").forEach((el) => {
      el.addEventListener("change", updateCleanupButton);
    });
    qs("#btn-cleanup").addEventListener("click", onCleanup);
    document.querySelectorAll(".nav-item").forEach((btn) => {
      if (btn.getAttribute("data-page") === "logs") btn.addEventListener("click", refreshCleanup);
    });
    refreshCleanup();
  }

  function renderEgg(data) {
    const item = data.egg_hatch;
    if (!item) return;
    const pill = qs("#egg-pill");
    if (pill) {
      pill.className = pillClass(data.run_status);
      pill.querySelector(".label").textContent = data.run_status_label;
    }
    const lines = [
      "在任意城点「农场」→「培育室」",
      "先点一次「派遣」（弹框点「是」）",
      "点空巢放蛋：先白色（只看第一张卡），白色没了用绿色（跳过 3 种禁用蛋），满屏往右划",
      "没空巢或白绿都用完后点「农场」回牧场、「出门」回城。不点「装填」「收取」「抽蛋」。",
    ];
    const mark = (text) => escapeHtml(text).replace(/「([^」]+)」/g, "「<b>$1</b>」");
    const flow = lines.map((line) => `<div>${mark(line)}</div>`).join("");
    const dots =
      `<div class="order-dots" aria-hidden="true">` +
      `<span class="filter-chip white"></span><span class="order-arrow">→</span>` +
      `<span class="filter-chip green"></span>` +
      `<span class="order-caption">放蛋顺序：先白后绿</span></div>`;
    qs("#egg-card").innerHTML =
      `<div class="row">${checkButton(item)}<div class="meta"><div class="name">${escapeHtml(item.name)}</div><div class="place">${escapeHtml(item.place || "")}</div></div>${statusBadge(item)}</div>` +
      `<div class="goods"><div class="goods-flow">${flow}</div>${dots}</div>`;

    const pudding = data.egg_hatch_pudding;
    const puddingCard = qs("#egg-pudding-card");
    if (puddingCard) {
      if (!pudding) {
        puddingCard.innerHTML = "";
      } else {
        const puddingLines = [
          "在任意城点「农场」→「培育室」（不点「派遣」）",
          "点空巢放蛋 → 选蛋页点绿色筛选",
          "只放绿框的布丁史莱姆蛋；没有就收尾回城",
          "和「自助孵蛋」互斥，只能勾一个。",
        ];
        const puddingFlow = puddingLines.map((line) => `<div>${mark(line)}</div>`).join("");
        puddingCard.innerHTML =
          `<div class="row">${checkButton(pudding)}<div class="meta"><div class="name">${escapeHtml(pudding.name)}</div><div class="place">${escapeHtml(pudding.place || "")}</div></div>${statusBadge(pudding)}</div>` +
          `<div class="goods"><div class="goods-flow">${puddingFlow}</div></div>` +
          `<div class="note warn">不会自动「派遣」，孵好后请手动收取；手动收完前切回「自助孵蛋」会把已孵好的布丁史莱姆派走。</div>`;
      }
    }
    const eggStart = qs("#btn-egg-start");
    const eggStop = qs("#btn-egg-stop");
    const running = data.run_status === "running";
    eggStart.disabled = running;
    eggStart.classList.toggle("is-running", running);
    eggStart.textContent = running ? "运行中…" : "开始孵蛋";
    eggStop.disabled = !running;
    eggStop.classList.toggle("enabled", running);
  }

  function render(data) {
    state.data = data;
    renderHome(data);
    renderDaily(data);
    renderWeekly(data);
    renderEvent(data);
    renderEgg(data);
    renderExplore(data);
    renderLogs(data);
    updateCleanupButton();
  }

  async function refresh() {
    try {
      const data = await fetchState();
      render(data);
    } catch (err) {
      console.error(err);
    }
  }

  const EGG_CONFIRM_TEXT = {
    egg_hatch:
      "勾选「自助孵蛋」前，请先去培育所确认没有需要手动收取的布丁史莱姆。自助孵蛋会自动点击「派遣」，可能把已孵好的布丁史莱姆派走。确认勾选吗？",
    egg_hatch_pudding:
      "勾选「孵布丁史莱姆」前，请先去培育所确认当前状态。该模式不会自动点击「派遣」，孵好后请手动去培育所收取。确认勾选吗？",
  };

  async function onToggle(taskId, checked) {
    // 两个孵蛋项勾选前先提醒一次；点取消就不勾。
    const tip = EGG_CONFIRM_TEXT[taskId];
    if (checked && tip && !window.confirm(tip)) return;
    const next = await call("set_checked", taskId, checked);
    if (next) render(next);
    else refresh();
  }

  function bind() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => showPage(btn.getAttribute("data-page")));
    });
    qs("#home-card-daily").addEventListener("click", () => showPage("daily"));
    qs("#home-card-weekly").addEventListener("click", () => showPage("weekly"));
    bindCleanup();
    qs("#btn-start").addEventListener("click", async () => {
      const next = await call("start");
      if (next) render(next);
    });
    qs("#btn-commission-toggle").addEventListener("click", async () => {
      const next = await call("set_all_commissions_checked", !state.commissionsAllChecked);
      if (next) render(next);
      else refresh();
    });
    qs("#btn-pause").addEventListener("click", async () => {
      const next = await call("pause");
      if (next) render(next);
    });
    qs("#btn-stop").addEventListener("click", async () => {
      const next = await call("stop");
      if (next) render(next);
    });
    qs("#btn-event-start").addEventListener("click", async () => {
      const next = await call("start_event");
      if (next) render(next);
    });
    qs("#btn-event-stop").addEventListener("click", async () => {
      const next = await call("pause");
      if (next) render(next);
    });
    qs("#btn-egg-start").addEventListener("click", async () => {
      const next = await call("start_egg_hatch");
      if (next) render(next);
    });
    qs("#btn-egg-stop").addEventListener("click", async () => {
      const next = await call("pause");
      if (next) render(next);
    });
    qs("#btn-explore-start").addEventListener("click", async () => {
      const next = await call("start_explore_team");
      if (next) render(next);
    });
    qs("#btn-explore-stop").addEventListener("click", async () => {
      const next = await call("pause");
      if (next) render(next);
    });
    const exploreModeSwitch = qs("#explore-mode-switch");
    if (exploreModeSwitch) {
      exploreModeSwitch.addEventListener("click", async (ev) => {
        const btn = ev.target.closest(".explore-mode-btn");
        if (!btn || btn.disabled) return;
        const next = await call("set_explore_mode", btn.getAttribute("data-mode"));
        if (next) render(next);
        else refresh();
      });
    }
    document.body.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".check");
      if (!btn) return;
      const id = btn.getAttribute("data-id");
      const checked = !btn.classList.contains("on");
      onToggle(id, checked);
    });
    const params = new URLSearchParams(window.location.search);
    if (params.get("page")) showPage(params.get("page"));
    else if (window.__PREVIEW_PAGE__) showPage(window.__PREVIEW_PAGE__);
  }

  function startPolling() {
    if (state.poll) return;
    state.poll = setInterval(() => {
      if (hasApi()) refresh();
    }, 500);
  }

  window.addEventListener("pywebviewready", () => {
    refresh();
    refreshCleanup();
    startPolling();
  });

  document.addEventListener("DOMContentLoaded", () => {
    bind();
    refresh();
    startPolling();
  });
})();
