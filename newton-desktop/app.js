"use strict";

const $ = (id) => document.getElementById(id);
let engineState = "unknown";
let chatBusy = false;
let models = [];
let profiles = [];
let virtuals = [];
let loadedModelName = "";
let loadedModelId = null;
// The engine endpoint the switch currently offers, decided by the pure
// module in refreshEngine and posted by the click.
let switchEndpoint = "/v1/newton/engine/on";

const CAPABILITIES = [
  "chat.general", "reasoning", "coding", "vision", "ocr", "asr", "tts", "memory",
];
const PLACEMENT = ["performance", "balanced", "capacity"];

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "content-type": "application/json", ...(options.headers || {}) },
  });
  const text = await response.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!response.ok) {
    const message =
      body?.error?.message ||
      body?.message ||
      `${response.status} ${response.statusText}`;
    const error = new Error(message);
    error.body = body;
    throw error;
  }
  return body;
}

function notice(message, kind = "ok") {
  const element = $("notice");
  element.textContent = message;
  element.dataset.kind = kind;
  element.hidden = false;
  clearTimeout(notice.timer);
  notice.timer = setTimeout(() => {
    element.hidden = true;
  }, 6000);
}

function formatDuration(totalSeconds) {
  const seconds = Math.max(0, Number(totalSeconds) || 0);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${seconds % 60}s`;
  return `${seconds}s`;
}

function formatBytes(bytes) {
  const value = Number(bytes) || 0;
  if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(1)} GiB`;
  if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(0)} MiB`;
  if (value >= 1024) return `${(value / 1024).toFixed(0)} KiB`;
  return `${value} B`;
}

function shortHash(value) {
  if (!value) return "—";
  const text = String(value);
  return text.length > 16 ? `${text.slice(0, 12)}…` : text;
}

function formatTime(epochSeconds) {
  if (!epochSeconds) return "—";
  return new Date(epochSeconds * 1000).toLocaleTimeString();
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => {
    switch (character) {
      case "&": return "&amp;";
      case "<": return "&lt;";
      case ">": return "&gt;";
      case '"': return "&quot;";
      default: return "&#39;";
    }
  });
}

function fillTable(id, rows, columns, emptyText) {
  const table = $(id);
  if (!table) return;
  table.querySelector("thead").innerHTML =
    "<tr>" + columns.map((column) => `<th>${escapeHtml(column.label)}</th>`).join("") + "</tr>";
  const body = table.querySelector("tbody");
  if (!rows.length) {
    body.innerHTML = `<tr><td class="empty" colspan="${columns.length}">${escapeHtml(emptyText)}</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map(
      (row) =>
        "<tr>" +
        columns
          .map((column) => {
            const cell = column.cell ? column.cell(row) : row[column.key];
            const wrap = column.wrap ? ' class="wrap"' : "";
            return `<td${wrap}>${cell && cell.html ? cell.html : escapeHtml(cell ?? "—")}</td>`;
          })
          .join("") +
        "</tr>"
    )
    .join("");
}

function statusCell(row) {
  const raw = row.status || "unknown";
  const status = raw === "completed" ? "ok" : raw;
  let label = status;
  if (status === "cancelled") {
    label =
      row.cancel_reason === "user"
        ? "Cancelled by you"
        : row.cancel_reason === "client_disconnect"
          ? "Connection closed"
          : row.cancel_reason === "shutdown"
            ? "Engine shut down"
            : `Cancelled (${row.cancel_reason || "unknown"})`;
  } else if ((status === "failed" || status === "rejected") && row.error_kind) {
    label = `${status} (${row.error_kind})`;
  }
  const className =
    status === "ok"
      ? "status-ok"
      : status === "failed"
        ? "status-bad"
        : status === "cancelled"
          ? "status-cancel"
          : "status-warn";
  return { html: `<span class="${className}">${escapeHtml(label)}</span>` };
}

// A context decision that ran on the characters-over-three estimate gets a
// warning in the panel, so the user is never told the tokenizer counted when
// it did not.
function countMethodCell(row) {
  if (row.count_method === "exact") {
    return { html: '<span class="status-ok">exact</span>' };
  }
  if (row.count_method === "estimated") {
    return { html: '<span class="status-warn">estimated</span>' };
  }
  return "—";
}

// A backend that does not declare the prompt-cache capability leaves the
// column null: "not reported", never 0, so a missing cache is never mistaken
// for a cold one.
function promptCacheCell(row) {
  if (row.prompt_tokens_cached === null || row.prompt_tokens_cached === undefined) {
    return "not reported";
  }
  return String(row.prompt_tokens_cached);
}

function maybe(text, render) {
  return text ? { html: render(text) } : "—";
}

// ─── Modal ───────────────────────────────────────────────────────────
function showModal(title, body) {
  $("modal-title").textContent = title;
  const target = $("modal-body");
  target.innerHTML = "";
  if (typeof body === "string") {
    const pre = document.createElement("pre");
    pre.className = "output";
    pre.textContent = body;
    target.appendChild(pre);
  } else {
    target.appendChild(body);
  }
  $("modal").hidden = false;
}

function closeModal() {
  $("modal").hidden = true;
}

function showJson(title, value) {
  showModal(title, JSON.stringify(value, null, 2));
}

// A small generic form. Fields: {name, label, type, value, options, placeholder}.
function openForm(title, fields, submit, hint) {
  const form = document.createElement("form");
  form.className = "form";
  if (hint) {
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = hint;
    form.appendChild(p);
  }
  fields.forEach((field) => {
    const label = document.createElement("label");
    label.className = "field";
    label.textContent = field.label;
    let input;
    if (field.type === "select") {
      input = document.createElement("select");
      (field.options || []).forEach((option) => {
        const value = typeof option === "object" ? option.value : option;
        const label = typeof option === "object" ? option.label ?? option.value : option;
        const item = document.createElement("option");
        item.value = String(value);
        item.textContent = String(label);
        input.appendChild(item);
      });
      if (field.value !== undefined) input.value = String(field.value);
    } else if (field.type === "textarea") {
      input = document.createElement("textarea");
      input.rows = 5;
      input.value = field.value || "";
    } else if (field.type === "checkbox") {
      input = document.createElement("input");
      input.type = "checkbox";
      input.checked = Boolean(field.value);
    } else {
      input = document.createElement("input");
      input.type = field.type || "text";
      if (field.step) input.step = field.step;
      if (field.value !== undefined) input.value = String(field.value);
    }
    input.name = field.name;
    if (field.placeholder) input.placeholder = field.placeholder;
    label.appendChild(input);
    form.appendChild(label);
  });
  const row = document.createElement("div");
  row.className = "row end";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "ghost";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", closeModal);
  const ok = document.createElement("button");
  ok.type = "submit";
  ok.className = "primary";
  ok.textContent = "Apply";
  row.append(cancel, ok);
  form.appendChild(row);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const values = {};
    fields.forEach((field) => {
      const input = form.querySelector(`[name="${field.name}"]`);
      if (field.type === "checkbox") values[field.name] = input.checked;
      else if (field.type === "number") values[field.name] = Number(input.value);
      else values[field.name] = input.value.trim();
    });
    ok.disabled = true;
    try {
      await submit(values);
      // A submit may replace the modal with a JSON result; keep that open.
      if (document.getElementById("modal-body").contains(form)) closeModal();
    } catch (error) {
      notice(`${title} failed: ${error.message}`, "bad");
      ok.disabled = false;
    }
  });
  showModal(title, form);
}

function modelOptions() {
  return models.map((model) => ({
    value: model.id,
    label: `#${model.id} ${model.name}${model.quantization ? ` (${model.quantization})` : ""}`,
  }));
}

function profileOptions(modelId) {
  const pool = modelId ? profiles.filter((profile) => profile.model_id === modelId) : profiles;
  return [{ value: "", label: "none" }].concat(
    pool.map((profile) => ({ value: profile.id, label: `${profile.id} — ${profile.name}` }))
  );
}

// ─── Engine ──────────────────────────────────────────────────────────
async function refreshEngine() {
  try {
    const status = await api("/v1/newton/engine");
    engineState = status.state;
    const pill = $("engine-state");
    pill.textContent = status.state;
    pill.dataset.state = status.state;

    $("stat-model").textContent = status.loaded_model ? status.loaded_model.name : "none";
    $("stat-model").title = status.loaded_model ? status.loaded_model.artifact_id : "";
    $("stat-variant").textContent = status.loaded_variant_id || "none";
    $("stat-runs").textContent = status.active_runs;
    $("stat-res").textContent = status.reservations;
    $("stat-uptime").textContent = formatDuration(status.engine_uptime_secs);
    $("stat-process").textContent = formatDuration(status.process_uptime_secs);
    loadedModelName = status.loaded_model ? status.loaded_model.name : "";
    loadedModelId = status.loaded_model ? status.loaded_model.id : null;
    refreshChatMeta();

    const button = $("switch");
    const switchButton = EngineButtons.engineButton(status);
    switchEndpoint = switchButton.endpoint;
    button.disabled = switchButton.disabled;
    button.dataset.intent = switchButton.intent;
    button.textContent = switchButton.label;
    $("unload").disabled = EngineButtons.unloadButton(status).disabled;
  } catch (error) {
    engineState = "unknown";
    const pill = $("engine-state");
    pill.textContent = "unreachable";
    pill.dataset.state = "error";
    $("switch").disabled = EngineButtons.engineButton(null).disabled;
    $("unload").disabled = EngineButtons.unloadButton(null).disabled;
    notice(`Cannot reach newtond: ${error.message}`, "bad");
  }
}

async function toggleEngine() {
  const button = $("switch");
  button.disabled = true;
  try {
    const report = await api(switchEndpoint, { method: "POST" });
    if (intent === "off") {
      const extra = report.timed_out ? " Runs were force-stopped." : "";
      notice(`Engine off.${extra}`, report.timed_out ? "bad" : "ok");
    } else {
      notice("Engine on. Loads are permitted.", "ok");
    }
  } catch (error) {
    notice(`Engine ${intent} failed: ${error.message}`, "bad");
  }
  await refreshEngine();
}

async function unloadModel() {
  try {
    await api("/v1/newton/unload", { method: "POST" });
    notice("Model unloaded.", "ok");
  } catch (error) {
    notice(`Unload failed: ${error.message}`, "bad");
  }
  await Promise.all([refreshEngine(), refreshScheduler()]);
}

// ─── Overview ────────────────────────────────────────────────────────
async function refreshHardware() {
  try {
    const hardware = await api("/v1/newton/hardware");
    const rows = [
      ["OS", hardware.os],
      ["CPU", hardware.cpu?.brand],
      ["Cores", `${hardware.cpu?.physical_cores ?? "?"} physical / ${hardware.cpu?.logical_cores ?? "?"} logical`],
      ["RAM", `${formatBytes(hardware.memory?.total_bytes)} total · ${formatBytes(hardware.memory?.available_bytes)} free`],
    ];
    (hardware.gpus || []).forEach((gpu, index) => {
      rows.push([
        `GPU ${index + 1}`,
        `${gpu.name} · ${gpu.vendor || "unknown"} · ${formatBytes(gpu.vram_total_bytes)} VRAM · ${formatBytes(gpu.vram_free_bytes)} free`,
      ]);
    });
    (hardware.disks || []).forEach((disk) => {
      rows.push([
        `Disk ${disk.mount_point || disk.name || ""}`,
        `${formatBytes(disk.total_bytes)} total · ${formatBytes(disk.available_bytes)} free${disk.removable ? " · removable" : ""}`,
      ]);
    });
    $("hardware").className = "kv";
    $("hardware").innerHTML = rows
      .map(([key, value]) => `<div><span>${escapeHtml(key)}</span><strong>${escapeHtml(value ?? "—")}</strong></div>`)
      .join("");
  } catch (error) {
    $("hardware").textContent = error.message;
  }
}

async function refreshBackends() {
  try {
    const data = await api("/v1/newton/backends");
    const wrap = $("backends");
    const items = data.backends || [];
    if (!items.length) {
      wrap.className = "list muted";
      wrap.textContent = "No backend registered.";
      return;
    }
    wrap.className = "list";
    wrap.innerHTML = items
      .map((backend) => {
        const caps = Object.entries(backend.capabilities || {})
          .filter(([, value]) => value === true)
          .map(([name]) => name);
        return `<div class="stack-item">
          <strong>${escapeHtml(backend.name)}${data.loaded && data.loaded.backend === backend.name ? " · loaded" : ""}</strong>
          <small>${escapeHtml(caps.join(", ") || "no capabilities declared")}</small>
        </div>`;
      })
      .join("");
  } catch (error) {
    $("backends").textContent = error.message;
  }
}

async function refreshScheduler() {
  try {
    const data = await api("/v1/newton/scheduler");
    $("scheduler-summary").className = "kv";
    $("scheduler-summary").innerHTML = [
      ["Claimed VRAM", formatBytes(data.claimed_vram_bytes)],
      ["Claimed RAM", formatBytes(data.claimed_ram_bytes)],
      ["Expert cache", formatBytes(data.claimed_expert_cache_bytes)],
      ["VRAM", `${formatBytes(data.snapshot?.vram_free)} free of ${formatBytes(data.snapshot?.vram_total)}`],
      ["RAM", `${formatBytes(data.snapshot?.ram_available)} free of ${formatBytes(data.snapshot?.ram_total)}`],
    ]
      .map(([key, value]) => `<div><span>${escapeHtml(key)}</span><strong>${escapeHtml(value)}</strong></div>`)
      .join("");
    fillTable(
      "reservations",
      data.reservations || [],
      [
        { label: "Reservation", key: "id" },
        { label: "Model", cell: (row) => row.model_id ?? "—" },
        { label: "VRAM", cell: (row) => formatBytes(row.claim?.vram_bytes) },
        { label: "RAM", cell: (row) => formatBytes(row.claim?.ram_bytes) },
        { label: "Expert cache", cell: (row) => formatBytes(row.claim?.expert_cache_bytes) },
      ],
      "No reservations."
    );
  } catch (error) {
    $("scheduler-summary").textContent = error.message;
  }
}

async function refreshDelta() {
  try {
    const data = await api("/v1/newton/resource-delta");
    $("delta").textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    $("delta").textContent = error.message;
  }
}

// ─── Models ──────────────────────────────────────────────────────────
// Fit verdicts come from the batch endpoint: one probe, every model, rows
// that are comparable with each other. The panel re-reads at most every 5
// seconds and on the explicit Refresh verdicts button, so a user staring
// at the table is not hammering nvidia-smi.
let fitVerdicts = { measured_at: 0, free_bytes: 0, byId: new Map(), reasonById: new Map(), error: null };
let fitFetchedAt = 0;
let fitFetchInFlight = null;

async function refreshFitVerdicts(force) {
  const now = Date.now();
  if (!force && now - fitFetchedAt < 5000) return;
  if (fitFetchInFlight) return fitFetchInFlight;
  fitFetchedAt = now;
  fitFetchInFlight = api("/v1/newton/models/fits-here")
    .then((data) => {
      fitVerdicts = {
        measured_at: data.measured_at,
        free_bytes: data.free_bytes,
        byId: new Map(data.models.map((row) => [row.id, row.verdict])),
        reasonById: new Map(data.models.filter((row) => row.archive_reason).map((row) => [row.id, row.archive_reason])),
        error: null,
      };
    })
    .catch((error) => {
      fitVerdicts = {
        measured_at: 0,
        free_bytes: 0,
        byId: new Map(),
        reasonById: new Map(),
        error: error.message,
      };
    })
    .finally(() => {
      fitFetchInFlight = null;
    });
  return fitFetchInFlight;
}

function fitCell(row) {
  return ModelTable.fitVerdictHtml(row, fitVerdicts.byId.get(row.id), {
    measured_at: fitVerdicts.measured_at,
    free_bytes: fitVerdicts.free_bytes,
    error: fitVerdicts.error,
    escapeHtml,
    formatBytes,
  });
}

async function refreshModels() {
  try {
    models = await api("/v1/newton/models");
    refreshChatMeta();
    await refreshFitVerdicts();
    renderModelTables();
  } catch (error) {
    $("models-table").querySelector("tbody").innerHTML =
      `<tr><td class="empty" colspan="7">${escapeHtml(error.message)}</td></tr>`;
  }
}

function renderModelTables() {
  const active = models.filter((row) => !row.archived);
  const archived = models.filter((row) => row.archived);
  fillTable(
    "models-table",
    active,
    [
      { label: "#", key: "id" },
      {
        label: "Name",
        cell: (row) => ({
          html: `<span title="${escapeHtml(row.path)}">${escapeHtml(row.name)}</span>` +
            (row.id === loadedModelId ? ` <span class="loaded-chip">Loaded</span>` : ""),
        }),
      },
      { label: "Quant", key: "quantization" },
      { label: "Size", cell: (row) => formatBytes(row.size_bytes) },
      { label: "Context here", cell: fitCell },
      { label: "SHA-256", cell: (row) => maybe(row.sha256, shortHash) },
      {
        label: "Actions",
        cell: (row) => ({
          html: `<span class="actions">
            <button class="small" data-act="load" data-id="${row.id}">Load</button>
            <button class="small" data-act="preview" data-id="${row.id}">Plan</button>
            <button class="small" data-act="recommend" data-id="${row.id}">Recommend</button>
            <button class="small" data-act="variant" data-id="${row.id}">Variant</button>
            <button class="small" data-act="reregister" data-id="${row.id}">Replace</button>
            <button class="small" data-act="archive" data-id="${row.id}">Archive</button>
          </span>`,
        }),
      },
    ],
    "No models yet. Use Import GGUF to add one."
  );
  fillTable(
    "archived-table",
    archived,
    [
      { label: "#", key: "id" },
      { label: "Name", cell: (row) => ({ html: `<span title="${escapeHtml(row.path)}">${escapeHtml(row.name)}</span>` }) },
      {
        label: "Reason",
        cell: (row) => {
          const reason = fitVerdicts.reasonById.get(row.id) || row.archive_reason;
          return reason ? archiveReasonText(reason) : "—";
        },
      },
      { label: "Context here", cell: fitCell },
      {
        label: "Actions",
        cell: (row) => ({
          html: `<span class="actions">
            <button class="small" data-act="unarchive" data-id="${row.id}">Unarchive</button>
          </span>`,
        }),
      },
    ],
    "Nothing is archived. Archive is a person's decision; the system never retires a model by itself."
  );
}

function archiveReasonText(reason) {
  return ModelTable.archiveReasonText(reason, escapeHtml);
}

function archiveDialog(model) {
  openForm(
    `Archive ${model.name}`,
    [
      {
        name: "kind",
        label: "Reason",
        type: "select",
        value: "user_requested",
        options: ModelTable.ARCHIVE_KINDS,
      },
      { name: "weights_gib", label: "Weights GiB (does_not_fit_hardware only)", type: "number", step: "0.01", value: (model.size_bytes / 1024 ** 3).toFixed(2) },
      { name: "usable_gib", label: "Usable VRAM GiB (does_not_fit_hardware only)", type: "number", step: "0.01" },
      { name: "note", label: "Note (other) or replacing SHA-256 (superseded)" },
    ],
    async (values) => {
      let reason;
      if (values.kind === "does_not_fit_hardware") {
        reason = {
          kind: values.kind,
          weights_bytes: Math.round(Number(values.weights_gib) * 1024 ** 3),
          usable_vram_bytes: Math.round(Number(values.usable_gib) * 1024 ** 3),
          measured_at: Math.floor(Date.now() / 1000),
        };
      } else if (values.kind === "superseded") {
        reason = { kind: values.kind, by_artifact_sha256: values.note.trim() };
      } else if (values.kind === "other") {
        reason = { kind: values.kind, note: values.note.trim() };
      } else {
        reason = { kind: values.kind };
      }
      await api(`/v1/newton/models/${model.id}/archive`, {
        method: "POST",
        body: JSON.stringify({ reason }),
      });
      notice(`Model ${model.name} archived.`, "ok");
      await Promise.all([refreshModels(), refreshOpenAiModels(), refreshProfiles()]);
    },
    ModelTable.ARCHIVE_DIALOG_NOTICE
  );
}

async function unarchiveModel(modelId) {
  await api(`/v1/newton/models/${modelId}/archive`, { method: "DELETE" });
  notice(`Model #${modelId} unarchived.`, "ok");
  await Promise.all([refreshModels(), refreshOpenAiModels(), refreshProfiles()]);
}

async function refreshOpenAiModels() {
  try {
    const data = await api("/v1/models");
    $("openai-models").textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    $("openai-models").textContent = error.message;
  }
}

function importModel() {
  openForm("Import GGUF", [{ name: "path", label: "File path", placeholder: "C:\\models\\model.Q4_K_M.gguf" }], async (values) => {
    const record = await api("/v1/newton/models", {
      method: "POST",
      body: JSON.stringify({ path: values.path }),
    });
    notice(`Imported #${record.id} ${record.name}.`, "ok");
    await refreshModels();
  });
}

function loadDialog(modelId) {
  openForm(
    `Load model #${modelId}`,
    [
      { name: "profile", label: "Placement profile", type: "select", value: "balanced", options: PLACEMENT },
      { name: "profile_id", label: "Behaviour profile", type: "select", options: profileOptions(modelId) },
      { name: "strict_verify", label: "Strict verify (hash the file again)", type: "checkbox", value: false },
    ],
    async (values) => {
      notice(`Loading model #${modelId}…`);
      const body = { model_id: modelId, profile: values.profile, strict_verify: values.strict_verify };
      if (values.profile_id) body.profile_id = values.profile_id;
      await api("/v1/newton/load", { method: "POST", body: JSON.stringify(body) });
      notice(`Model #${modelId} loaded.`, "ok");
      await Promise.all([refreshEngine(), refreshScheduler()]);
    }
  );
}

function previewDialog(modelId) {
  openForm(
    "Placement preview",
    [
      { name: "model_id", label: "Model", type: "select", value: modelId, options: modelOptions() },
      { name: "profile", label: "Placement profile", type: "select", value: "balanced", options: PLACEMENT },
    ],
    async (values) => {
      const plan = await api("/v1/newton/schedule/preview", {
        method: "POST",
        body: JSON.stringify({ model_id: values.model_id, profile: values.profile }),
      });
      $("preview-out").textContent = JSON.stringify(plan, null, 2);
      showJson("Placement preview", plan);
    }
  );
}

async function recommendModel(modelId) {
  try {
    const data = await api(`/v1/newton/models/${modelId}/recommendation?profile=balanced`);
    showJson(`Recommendation for #${modelId}`, data);
  } catch (error) {
    notice(`Recommendation failed: ${error.message}`, "bad");
  }
}

function variantDialog(modelId) {
  openForm(
    `Register variant for #${modelId}`,
    [
      { name: "path", label: "Variant GGUF path", placeholder: "C:\\models\\model-abliterated.Q4_K_M.gguf" },
      { name: "variant", label: "Variant kind", type: "select", value: "abliterated", options: [
        { value: "native", label: "native" },
        { value: "abliterated", label: "abliterated" },
        { value: "custom", label: "custom" },
      ] },
      { name: "label", label: "Custom label (for custom only)", placeholder: "my-finetune" },
    ],
    async (values) => {
      const variant =
        values.variant === "custom" ? { custom: { label: values.label || "custom" } } : values.variant;
      const record = await api(`/v1/newton/models/${modelId}/variants`, {
        method: "POST",
        body: JSON.stringify({ path: values.path, variant }),
      });
      notice(`Variant ${record.id} registered.`, "ok");
      showJson("Registered variant", record);
    }
  );
}

function reregisterDialog(modelId) {
  openForm(
    `Replace artifact for #${modelId}`,
    [
      { name: "path", label: "New GGUF path (blank keeps the same path)", placeholder: "C:\\models\\model.Q4_K_M.gguf" },
      { name: "migrate_profiles", label: "Migrate profiles to the new artifact", type: "checkbox", value: false },
    ],
    async (values) => {
      const body = { confirm: true, migrate_profiles: values.migrate_profiles };
      if (values.path) body.path = values.path;
      const outcome = await api(`/v1/newton/models/${modelId}/reregister`, {
        method: "POST",
        body: JSON.stringify(body),
      });
      notice(`Artifact replaced for #${modelId}.`, "ok");
      showJson("Reregister outcome", outcome);
    },
    "The model must be unloaded. Profiles block the change unless you migrate them."
  );
}

// ─── Profiles and virtual models ─────────────────────────────────────
async function refreshProfiles() {
  try {
    profiles = await api("/v1/newton/profiles");
    fillTable(
      "profiles-table",
      profiles,
      [
        { label: "ID", key: "id" },
        { label: "Name", key: "name" },
        { label: "Model", cell: (row) => `#${row.model_id}` },
        { label: "Variant", cell: (row) => row.variant_id || (typeof row.variant === "string" ? row.variant : row.variant?.custom?.label || "native") },
        { label: "Temp", cell: (row) => row.generation?.temperature ?? "—" },
        { label: "Max tokens", cell: (row) => row.generation?.max_tokens ?? "—" },
        {
          label: "Actions",
          cell: (row) => ({
            html: `<span class="actions">
              <button class="small" data-prof="${escapeHtml(row.id)}">Edit</button>
              <button class="small" data-delprof="${escapeHtml(row.id)}">Delete</button>
            </span>`,
          }),
        },
      ],
      "No profiles yet."
    );
    const select = $("chat-profile");
    const current = select.value;
    select.innerHTML = '<option value="">none</option>' +
      profiles.map((profile) => `<option value="${escapeHtml(profile.id)}">${escapeHtml(profile.id)} — ${escapeHtml(profile.name)}</option>`).join("");
    if (current) select.value = current;
  } catch (error) {
    $("profiles-table").querySelector("tbody").innerHTML =
      `<tr><td class="empty" colspan="7">${escapeHtml(error.message)}</td></tr>`;
  }
}

function profileDialog(existing) {
  const profile = existing || {};
  openForm(
    existing ? `Edit profile ${profile.id}` : "New profile",
    [
      { name: "id", label: "ID", value: profile.id || "", placeholder: "developer" },
      { name: "name", label: "Name", value: profile.name || "", placeholder: "Developer" },
      { name: "model_id", label: "Model", type: "select", value: profile.model_id, options: modelOptions() },
      { name: "variant", label: "Variant kind", type: "select", value: profile.variant || "native", options: [
        { value: "native", label: "native" },
        { value: "abliterated", label: "abliterated" },
        { value: "custom", label: "custom" },
      ] },
      { name: "system_prompt", label: "System prompt", type: "textarea", value: profile.system_prompt || "" },
      { name: "temperature", label: "Temperature", type: "number", step: "0.1", value: profile.generation?.temperature ?? 0.7 },
      { name: "max_tokens", label: "Max tokens", type: "number", value: profile.generation?.max_tokens ?? 1024 },
      { name: "tools", label: "Tool permissions (comma separated)", value: (profile.tool_permissions || []).join(", ") },
    ],
    async (values) => {
      const body = {
        id: values.id,
        name: values.name || values.id,
        model_id: values.model_id,
        variant: values.variant,
        system_prompt: values.system_prompt,
        generation: { temperature: values.temperature, max_tokens: values.max_tokens },
        tool_permissions: values.tools ? values.tools.split(",").map((item) => item.trim()).filter(Boolean) : [],
      };
      await api("/v1/newton/profiles", { method: "POST", body: JSON.stringify(body) });
      notice(`Profile ${body.id} saved.`, "ok");
      await refreshProfiles();
    }
  );
}

async function deleteProfile(id) {
  if (!window.confirm(`Delete profile ${id}?`)) return;
  try {
    await api(`/v1/newton/profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
    notice(`Profile ${id} deleted.`, "ok");
    await refreshProfiles();
  } catch (error) {
    notice(`Delete failed: ${error.message}`, "bad");
  }
}

async function refreshVirtuals() {
  try {
    virtuals = await api("/v1/newton/virtual-models");
    fillTable(
      "virtual-table",
      virtuals,
      [
        { label: "ID", key: "id" },
        { label: "Name", key: "name" },
        {
          label: "Bindings",
          cell: (row) => ({
            html: (row.bindings || [])
              .map((binding) => `${escapeHtml(binding.capability)} → #${binding.model_id}${binding.profile_id ? ` (${escapeHtml(binding.profile_id)})` : ""}`)
              .join("<br>") || "—",
          }),
        },
        {
          label: "Actions",
          cell: (row) => ({
            html: `<span class="actions">
              <button class="small" data-virt="${escapeHtml(row.id)}">Edit</button>
              <button class="small" data-delvirt="${escapeHtml(row.id)}">Delete</button>
            </span>`,
          }),
        },
      ],
      "No virtual models yet."
    );
  } catch (error) {
    $("virtual-table").querySelector("tbody").innerHTML =
      `<tr><td class="empty" colspan="4">${escapeHtml(error.message)}</td></tr>`;
  }
}

function virtualDialog(existing) {
  const virtual = existing || {};
  openForm(
    existing ? `Edit virtual model ${virtual.id}` : "New virtual model",
    [
      { name: "id", label: "ID", value: virtual.id || "", placeholder: "hermes-prime" },
      { name: "name", label: "Name", value: virtual.name || "", placeholder: "Hermes Prime" },
      {
        name: "bindings",
        label: "Bindings (JSON)",
        type: "textarea",
        value: JSON.stringify(virtual.bindings || [{ capability: "coding", model_id: models[0]?.id || 1, priority: 0 }], null, 2),
      },
    ],
    async (values) => {
      let bindings;
      try {
        bindings = JSON.parse(values.bindings);
      } catch {
        throw new Error("bindings is not valid JSON");
      }
      const body = { id: values.id, name: values.name || values.id, bindings };
      await api("/v1/newton/virtual-models", { method: "POST", body: JSON.stringify(body) });
      notice(`Virtual model ${body.id} saved.`, "ok");
      await refreshVirtuals();
    },
    "A binding is {\"capability\":\"coding\",\"model_id\":1,\"profile_id\":\"developer\",\"priority\":0}."
  );
}

async function deleteVirtual(id) {
  if (!window.confirm(`Delete virtual model ${id}?`)) return;
  try {
    await api(`/v1/newton/virtual-models/${encodeURIComponent(id)}`, { method: "DELETE" });
    notice(`Virtual model ${id} deleted.`, "ok");
    await refreshVirtuals();
  } catch (error) {
    notice(`Delete failed: ${error.message}`, "bad");
  }
}

function resolveDialog() {
  openForm(
    "Resolve capability",
    [
      { name: "virtual_model_id", label: "Virtual model", type: "select", options: virtuals.map((item) => ({ value: item.id, label: `${item.id} — ${item.name}` })) },
      { name: "capability", label: "Capability", type: "select", value: "coding", options: CAPABILITIES },
    ],
    async (values) => {
      const resolved = await api("/v1/newton/resolve", {
        method: "POST",
        body: JSON.stringify(values),
      });
      showJson("Resolved binding", resolved);
    }
  );
}

function routeDialog() {
  openForm(
    "Add MoE route",
    [
      { name: "model_id", label: "Model", type: "select", options: modelOptions() },
      { name: "variant_id", label: "Variant ID (optional)", placeholder: "variant_1_abliterated" },
      { name: "layer", label: "MoE layer", type: "number", value: 0 },
      { name: "experts", label: "Expert indices (comma separated)", placeholder: "1, 4, 9" },
    ],
    async (values) => {
      const body = { model_id: values.model_id, layer: values.layer };
      if (values.variant_id) body.variant_id = values.variant_id;
      body.experts = String(values.experts || "")
        .split(",")
        .map((item) => item.trim())
        .filter(Boolean)
        .map((item) => Number(item));
      if (!body.experts.length) throw new Error("expert list is empty");
      const result = await api("/v1/newton/moe/routes", { method: "POST", body: JSON.stringify(body) });
      notice(`${result.recorded} experts recorded.`, "ok");
    }
  );
}

// ─── Chat ────────────────────────────────────────────────────────────
const SHELL_LANGS = new Set([
  "sh", "bash", "shell", "zsh", "powershell", "ps1", "cmd", "bat", "console",
]);
const TEXT_EXTENSIONS = new Set([
  "txt", "md", "markdown", "json", "jsonl", "js", "jsx", "ts", "tsx", "py", "rs",
  "go", "java", "c", "h", "cpp", "hpp", "cs", "rb", "php", "html", "htm", "css",
  "scss", "xml", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "csv", "tsv",
  "sql", "log", "sh", "ps1", "bat",
]);
const MAX_ATTACHMENTS = 24;
const MAX_TEXT_BYTES = 48 * 1024;
const MAX_CONTEXT_BYTES = 96 * 1024;
const MAX_HISTORY = 20;

const EMPTY_STATE =
  '<div id="chat-empty" class="chat-empty">' +
  '<span class="mark big">N</span>' +
  '<h2>How can Newton help?</h2>' +
  '<p class="muted">Ask a question, attach files or a folder, and use Terminal or Preview when you need them.</p>' +
  '<div class="chips">' +
  '<button class="chip" data-suggest="What model is loaded, and how much VRAM does it use?">About the loaded model</button>' +
  '<button class="chip" data-suggest="Write a short Python script that lists the files in this folder.">Write a script</button>' +
  '<button class="chip" data-suggest="Explain the scheduler ledger in simple words.">Explain the scheduler</button>' +
  "</div></div>";

const chat = { messages: [], attachments: [] };
const CHAT_STORE_KEY = "newton.chatSessions.v1";
const MAX_CHAT_SESSIONS = 30;
let chatSessions = [];
let activeChatId = null;
let currentPane = "terminal";
let terminalHistory = [];
let terminalCursor = -1;
let previewState = { kind: "none", name: "", html: "", text: "", url: "" };

function isTextFile(file) {
  const name = String(file.name || "").toLowerCase();
  const dot = name.lastIndexOf(".");
  const extension = dot >= 0 ? name.slice(dot + 1) : "";
  return (
    (file.type || "").startsWith("text/") ||
    TEXT_EXTENSIONS.has(extension) ||
    ["json", "yaml", "yml", "xml", "toml"].includes(file.type.split("/")[1] || "")
  );
}

function autoGrow() {
  const input = $("prompt");
  if (!input) return;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
}

function refreshChatMeta() {
  const meta = $("chat-meta");
  if (!meta) return;
  const loaded = models.find((model) => model.id === loadedModelId) || null;
  const quant = loaded?.quantization ? ` · ${loaded.quantization}` : "";
  const model = loadedModelName || "no model loaded";
  const state = engineState === "on" ? "engine on" : `engine ${engineState}`;
  const turns = chat.messages.filter((message) => message.role === "user").length;
  meta.textContent = `${model}${quant} · ${state} · ${turns ? `${turns} message${turns === 1 ? "" : "s"}` : "new chat"}`;
  const note = $("chat-model-note");
  if (!note) return;
  const lowBit = Boolean(loaded?.quantization && /^(IQ1|IQ2|Q1|Q2)/i.test(loaded.quantization));
  note.hidden = !lowBit;
  note.textContent = lowBit
    ? `${loaded.quantization} is a very low-bit file, so its text is weak. Load a higher-bit model in Models, and set Temp to 0.2, for better answers.`
    : "";
  refreshModelBar();
  renderSideCards();
}

// ─── Model bar and model sheet ───────────────────────────────────────
let hardwareInfo = null;
let backendInfo = null;
let fits = new Map();
const sheetExpanded = new Set();
let downloadTimer = null;
const downloadDone = new Set();

function formatGB(bytes) {
  const value = Number(bytes) || 0;
  if (value >= 1e9) return `${(value / 1e9).toFixed(value >= 1e10 ? 1 : 2)} GB`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(0)} MB`;
  return formatBytes(value);
}

function modelById(id) {
  return models.find((model) => model.id === id) || null;
}

function refreshModelBar() {
  const button = $("chat-model-btn");
  if (!button) return;
  const loaded = modelById(loadedModelId);
  button.dataset.loaded = loaded ? "true" : "false";
  $("chat-model-name").textContent = loadedModelName || "No model loaded";
  $("chat-model-quant").textContent = loaded
    ? loaded.quantization ? `· ${loaded.quantization}` : ""
    : "· choose one";
}

function modelCapabilities(model) {
  const caps = ["text"];
  if (model.moe_layer_count) caps.push("MoE");
  if ((model.context_length || 0) >= 32768) caps.push("long context");
  if (/^(IQ1|IQ2|Q1|Q2)/i.test(model.quantization || "")) caps.push("low-bit");
  if ((model.parameter_count || 0) >= 20e9) caps.push("large");
  return caps;
}

async function refreshChatUsage() {
  const target = $("chat-usage");
  if (!target) return;
  try {
    hardwareInfo = await api("/v1/newton/hardware");
    const gpus = hardwareInfo.gpus || [];
    const vram = gpus.reduce((sum, gpu) => sum + (gpu.vram_total_bytes || 0), 0);
    const vramFree = gpus.reduce((sum, gpu) => sum + (gpu.vram_free_bytes || 0), 0);
    target.textContent = `VRAM ${formatGB(vramFree)} free of ${formatGB(vram)} · RAM ${formatGB(hardwareInfo.memory?.available_bytes)} free of ${formatGB(hardwareInfo.memory?.total_bytes)}`;
  } catch {
    target.textContent = "Usage not available";
  }
}

function fitLine(rec) {
  if (!rec) return { kind: "muted", text: "Fit not calculated for this file." };
  const need = formatGB(rec.estimated_total_bytes);
  if (backendInfo?.capabilities?.gpu_layer_offload === false) {
    return rec.fits_ram
      ? { kind: "ok", text: `CPU only: this llama.cpp build has no GPU offload. About ${need} of RAM.` }
      : { kind: "bad", text: `Too large: about ${need} needed, and RAM is not enough.` };
  }
  if (rec.fits_vram) {
    return { kind: "ok", text: `Fits in VRAM: about ${need} needed, ${formatGB(rec.vram_budget_bytes)} budget.` };
  }
  if (rec.fits_ram) {
    return { kind: "warn", text: `Part GPU: ${rec.gpu_layers} layers on the GPU, the rest in RAM. About ${need} total.` };
  }
  return { kind: "bad", text: `Too large for this PC: about ${need} needed, and RAM is not enough.` };
}

function modelDetailHtml(model, rec) {
  const rows = [
    ["Size", formatGB(model.size_bytes)],
    ["Architecture", model.architecture || "—"],
    ["Parameters", model.parameter_count ? `${(model.parameter_count / 1e9).toFixed(1)} B` : "—"],
    ["Quantization", model.quantization || "—"],
    ["Context", model.context_length ? `${model.context_length} tokens` : "—"],
    ["Layers", model.block_count ?? "—"],
    ["Experts", model.moe_layer_count ? `${model.expert_count ?? "?"} total, ${model.expert_used_count ?? "?"} used per token` : "dense"],
    ["Embedding", model.embedding_length ?? "—"],
    ["Heads / KV heads", `${model.head_count ?? "—"} / ${model.head_count_kv ?? "—"}`],
    ["License", model.license || "—"],
    ["Imported", model.imported_at ? new Date(model.imported_at * 1000).toLocaleString() : "—"],
    ["SHA-256", shortHash(model.sha256)],
  ];
  if (rec) {
    rows.push(["This PC estimate", `${formatGB(rec.estimated_total_bytes)} total, ${formatGB(rec.kv_cache_bytes)} KV cache`]);
    rows.push(["GPU layers", `${rec.gpu_layers} of ${model.block_count ?? "?"}`]);
    rows.push(["Context used", `${rec.context_length} tokens, ${rec.threads} threads`]);
  }
  rows.push(["Path", model.path]);
  return `<div class="model-detail">${rows
    .map(
      ([key, value]) =>
        `<div class="${key === "Path" ? "full" : ""}"><span>${escapeHtml(key)}</span><strong title="${escapeHtml(String(value))}">${escapeHtml(String(value))}</strong></div>`
    )
    .join("")}${
    rec && rec.reasons ? `<div class="full muted">${escapeHtml(rec.reasons.join(" · "))}</div>` : ""
  }</div>`;
}

function modelRowHtml(model) {
  const loaded = model.id === loadedModelId;
  const rec = fits.get(model.id);
  const fit = fitLine(rec);
  const caps = modelCapabilities(model)
    .map((cap) => `<span class="badge">${escapeHtml(cap)}</span>`)
    .join(" ");
  return `<div class="model-row ${loaded ? "loaded" : ""}" data-row="${model.id}">
    <div class="model-row-head">
      <div class="model-main">
        <div class="model-title">${escapeHtml(model.name)} ${loaded ? '<span class="badge ok">loaded</span>' : ""}</div>
        <div class="model-sub">${escapeHtml(model.quantization || "quant unknown")} · ${formatGB(model.size_bytes)} · ${model.context_length ? `${model.context_length} context` : "context unknown"} · ${caps}</div>
        <div class="model-fit ${fit.kind}">${escapeHtml(fit.text)}</div>
      </div>
      <div class="row">
        <button class="primary small" type="button" data-load-model="${model.id}" ${loaded ? "disabled" : ""}>${loaded ? "Loaded" : "Load"}</button>
        <button class="ghost small" type="button" data-expand-model="${model.id}">${sheetExpanded.has(model.id) ? "Hide" : "Details"}</button>
      </div>
    </div>
    ${sheetExpanded.has(model.id) ? modelDetailHtml(model, rec) : ""}
  </div>`;
}

function renderModelList() {
  const target = $("model-list");
  if (!target) return;
  const query = ($("model-search").value || "").trim().toLowerCase();
  const visible = models.filter(
    (model) =>
      !query ||
      `${model.name} ${model.quantization || ""} ${model.path}`.toLowerCase().includes(query)
  );
  target.innerHTML = visible.length
    ? visible.map(modelRowHtml).join("")
    : `<p class="muted">${models.length ? "No model matches the search." : "No models yet. Import a GGUF or download one."}</p>`;
}

// ── Hugging Face search ──────────────────────────────────────────────
let hubSearchTimer = null;
let hubSearchSeq = 0;
let hubSearchController = null;

function resetHubSearch() {
  clearTimeout(hubSearchTimer);
  hubSearchSeq += 1;
  if (hubSearchController) hubSearchController.abort();
  hubSearchController = null;
  const panel = $("hub-panel");
  const list = $("hub-list");
  if (panel) panel.hidden = true;
  if (list) list.innerHTML = "";
}

function queueHubSearch() {
  const query = ($("model-search").value || "").trim();
  clearTimeout(hubSearchTimer);
  hubSearchSeq += 1;
  if (hubSearchController) hubSearchController.abort();
  hubSearchController = null;
  if (query.length < 2) {
    resetHubSearch();
    return;
  }
  const panel = $("hub-panel");
  if (panel) panel.hidden = false;
  $("hub-state").textContent = "Searching…";
  $("hub-list").innerHTML = "";
  hubSearchTimer = setTimeout(() => searchHub(query), 350);
}

async function searchHub(query) {
  const seq = ++hubSearchSeq;
  if (hubSearchController) hubSearchController.abort();
  hubSearchController = new AbortController();
  try {
    const data = await api(
      `/v1/newton/hub/search?q=${encodeURIComponent(query)}&limit=12`,
      { signal: hubSearchController.signal }
    );
    if (seq !== hubSearchSeq) return;
    renderHubResults(data.items || []);
  } catch (error) {
    if (error.name === "AbortError" || seq !== hubSearchSeq) return;
    renderHubError(error.message);
  }
}

function hubRowHtml(item) {
  const repo = String(item.repo || "");
  const gated = item.gated && item.gated !== false;
  return `<div class="model-row hub-row">
    <div class="model-row-head">
      <div class="model-main">
        <div class="model-title">${escapeHtml(repo)} ${gated ? '<span class="badge">gated</span>' : ""}</div>
        <div class="model-sub">${Number(item.downloads || 0).toLocaleString()} downloads · ${Number(item.likes || 0).toLocaleString()} likes</div>
      </div>
      <div class="row">
        <button class="primary small" type="button" data-hub-download="${escapeHtml(repo)}">Download</button>
      </div>
    </div>
  </div>`;
}

function renderHubResults(items) {
  const panel = $("hub-panel");
  if (!panel) return;
  panel.hidden = false;
  $("hub-state").textContent = items.length
    ? `${items.length} repo${items.length === 1 ? "" : "s"}`
    : "No GGUF repos found.";
  $("hub-list").innerHTML = items.map(hubRowHtml).join("");
}

function renderHubError(message) {
  const panel = $("hub-panel");
  if (!panel) return;
  panel.hidden = false;
  $("hub-state").textContent = message;
  $("hub-list").innerHTML = "";
}

async function downloadHubRepo(repo, button) {
  const original = button.textContent;
  button.disabled = true;
  button.textContent = "Finding…";
  try {
    const data = await api(`/v1/newton/hub/files?repo=${encodeURIComponent(repo)}`);
    const file = data.recommended;
    if (!file) throw new Error("no GGUF file found");
    const repoPath = repo.split("/").map(encodeURIComponent).join("/");
    const filePath = file.split("/").map(encodeURIComponent).join("/");
    const url = `https://huggingface.co/${repoPath}/resolve/main/${filePath}`;
    const filename = file.split("/").pop();
    await api("/v1/newton/models/downloads", {
      method: "POST",
      body: JSON.stringify({ url, filename }),
    });
    notice(`Download started: ${filename}`, "ok");
    button.textContent = "Started";
    await refreshDownloads();
  } catch (error) {
    notice(`Download failed: ${error.message}`, "bad");
    button.disabled = false;
    button.textContent = original;
  }
}

async function loadFits() {
  if (!backendInfo) {
    try {
      backendInfo = (await api("/v1/newton/backends")).backends?.[0] || null;
    } catch {
      backendInfo = null;
    }
  }
  const profile = $("model-fit-profile").value;
  const next = new Map();
  await Promise.all(
    models.map(async (model) => {
      try {
        next.set(
          model.id,
          await api(`/v1/newton/models/${model.id}/recommendation?profile=${encodeURIComponent(profile)}`)
        );
      } catch {
        next.set(model.id, null);
      }
    })
  );
  fits = next;
  renderModelList();
}

async function refreshUsageFacts() {
  const target = $("model-usage");
  if (!target) return;
  try {
    hardwareInfo = await api("/v1/newton/hardware");
    const scheduler = await api("/v1/newton/scheduler");
    const gpus = hardwareInfo.gpus || [];
    const disk = (hardwareInfo.disks || []).reduce(
      (best, item) => (!best || (item.available_bytes || 0) > (best.available_bytes || 0) ? item : best),
      null
    );
    const rows = [
      ["VRAM", `${formatGB(gpus.reduce((sum, gpu) => sum + (gpu.vram_free_bytes || 0), 0))} free of ${formatGB(gpus.reduce((sum, gpu) => sum + (gpu.vram_total_bytes || 0), 0))}`],
      ["RAM", `${formatGB(hardwareInfo.memory?.available_bytes)} free of ${formatGB(hardwareInfo.memory?.total_bytes)}`],
      ["Disk (SSD)", disk ? `${formatGB(disk.available_bytes)} free of ${formatGB(disk.total_bytes)}` : "—"],
      ["Claimed VRAM", formatGB(scheduler.claimed_vram_bytes)],
      ["Claimed RAM", formatGB(scheduler.claimed_ram_bytes)],
      ["Accelerator", gpus.length ? gpus.map((gpu) => gpu.name).join(", ") : "CPU only"],
      [
        "Engine",
        backendInfo
          ? `llama.cpp · ${backendInfo.capabilities?.gpu_layer_offload ? "GPU offload" : "CPU only"} · max ${backendInfo.capabilities?.max_context_length?.toLocaleString?.() || backendInfo.capabilities?.max_context_length || "?"} context`
          : "reading…",
      ],
    ];
    target.className = "kv";
    target.innerHTML = rows
      .map(([key, value]) => `<div><span>${escapeHtml(key)}</span><strong title="${escapeHtml(value)}">${escapeHtml(value)}</strong></div>`)
      .join("");
  } catch (error) {
    target.textContent = error.message;
  }
}

function downloadRowHtml(item) {
  const total = item.bytes_total || 0;
  const percent = total ? Math.min(100, Math.round((item.bytes_done / total) * 100)) : 0;
  const label =
    item.status === "running"
      ? `${formatGB(item.bytes_done)}${total ? ` of ${formatGB(total)} · ${percent}%` : ""}`
      : item.status;
  return `<div class="download-item">
    <strong>${escapeHtml(String(item.file).split(/[\\/]/).pop())}</strong>
    <div class="muted">${escapeHtml(label)}${item.error ? ` · ${escapeHtml(item.error)}` : ""}</div>
    <div class="download-bar"><i style="width:${percent}%"></i></div>
  </div>`;
}

async function refreshDownloads() {
  const target = $("download-list");
  if (!target) return;
  try {
    const data = await api("/v1/newton/models/downloads");
    const items = data.downloads || [];
    target.innerHTML = items.map(downloadRowHtml).join("");
    let finished = false;
    for (const item of items) {
      if (item.status === "done" && !downloadDone.has(item.id)) {
        downloadDone.add(item.id);
        finished = true;
      }
    }
    if (finished) {
      await refreshModels();
      await loadFits();
    }
    const running = items.some((item) => item.status === "running");
    if (running && !downloadTimer) downloadTimer = setInterval(refreshDownloads, 1500);
    if (!running && downloadTimer) {
      clearInterval(downloadTimer);
      downloadTimer = null;
    }
  } catch {
    // The list is optional; the sheet still works.
  }
}

async function startDownload() {
  const input = $("download-url");
  const url = input.value.trim();
  if (!url) return;
  $("download-start").disabled = true;
  try {
    await api("/v1/newton/models/downloads", {
      method: "POST",
      body: JSON.stringify({ url }),
    });
    input.value = "";
    notice("Download started.", "ok");
    await refreshDownloads();
  } catch (error) {
    notice(`Download failed: ${error.message}`, "bad");
  } finally {
    $("download-start").disabled = false;
  }
}

async function refreshCatalog() {
  const target = $("catalog-list");
  if (!target) return;
  try {
    const data = await api("/v1/newton/catalog");
    const entries = data.entries || [];
    const run = data.last_run || null;
    const snapshot = run?.hardware_snapshot || null;
    const runTarget = $("catalog-run");
    if (runTarget) runTarget.innerHTML = CatalogPanel.catalogRunHtml(run);
    target.innerHTML = entries.length
      ? entries.map((entry) => catalogRowHtml(entry, snapshot)).join("")
      : '<p class="muted">No catalog entries. Click Discover to list models from the Hub.</p>';
  } catch (error) {
    target.textContent = error.message;
  }
}

function catalogRowHtml(entry, snapshot) {
  const profile = entry.capability_profile || {};
  const derivedNames = (profile.derived || []).map((claim) => claim.name);
  const names = [
    ...derivedNames,
    ...(profile.declared || [])
      .map((claim) => claim.name)
      .filter((name) => !derivedNames.includes(name))
      .map((name) => `${name} (claim)`),
  ];
  const imported = entry.store_status?.status === "imported" ? "imported" : "";
  const fileCount = (entry.file_list || []).length;
  const fitNote = CatalogPanel.catalogFitNote(entry, snapshot);
  const fitClass = entry.fit_verdict === "clean"
    ? "fits"
    : entry.fit_verdict === "marginal"
      ? "marginal"
      : entry.fit_verdict === "no_fit" ? "no-fit" : "muted";
  const fitText = entry.fit_verdict === "no_fit"
    ? `⚠ predicted not to fit this PC${fitNote ? ` — ${fitNote}` : ""}`
    : fitNote;
  const fitTitle = "At load, context and KV cache also use memory. Free memory includes the loaded model and excludes reclaimable cache.";
  return `<div class="catalog-row">
    <div class="catalog-title">${escapeHtml(entry.repo_id)} <span class="badge">${escapeHtml(entry.revision)}</span>${imported ? '<span class="badge ok">imported</span>' : ""}</div>
    <div class="model-sub">${formatGB(entry.estimated_weight_bytes)} · ${fileCount} ${fileCount === 1 ? "file" : "files"} · ${escapeHtml(names.join(", ") || "no capabilities yet")} · ${entry.tokenizer_identity ? "tokenizer known" : "tokenizer unknown"}</div>
    <div class="model-sub ${fitClass}" title="${escapeHtml(fitTitle)}">${escapeHtml(fitText)}</div>
    <div class="row end"><button class="ghost small" type="button" data-import-catalog="${escapeHtml(entry.catalog_id)}">Import file…</button></div>
  </div>`;
}

// The route returns a stable error.code. The UI reads the code, not the
// message, so a message edit does not change the UI.
const CATALOG_ERROR_LABELS = {
  discover_in_progress: "A discovery is already running. Wait for it to finish.",
  internal_error: "Discovery stopped because of an internal error.",
};

function catalogErrorText(error) {
  const code = error?.body?.error?.code || "";
  const label = CATALOG_ERROR_LABELS[code];
  const message = error?.message || "Discovery failed.";
  // An unknown code keeps the message, with a warning badge and the raw code.
  return { text: label || `⚠ ${message}`, code };
}

async function discoverCatalog() {
  const button = $("catalog-discover");
  button.disabled = true;
  button.textContent = "Discovering…";
  try {
    const result = await api("/v1/newton/catalog/discover", {
      method: "POST",
      body: "{}",
    });
    const report = result.report || {};
    const added = (report.added || []).length;
    const skipped = (report.skipped || []).length;
    const failed = (report.failed || []).length;
    const noFit = report.no_fit || 0;
    const marginal = report.marginal || 0;
    const reason = report.truncated_reason
      ? CatalogPanel.CATALOG_TRUNCATION_LABELS[report.truncated_reason] || report.truncated_reason
      : "";
    const resume = CatalogPanel.CATALOG_RESUME_TEXT[report.resume] || "";
    const pageError =
      report.page_error && !reason
        ? ` The Hub page failed: ${CatalogPanel.CATALOG_FAILURE_LABELS[report.page_error] || report.page_error}.`
        : "";
    notice(
      `Catalog run ${report.status || "partial"}: ${added} added, ${noFit} no-fit, ${marginal} marginal, ${skipped} skipped, ${failed} failed${reason ? `; ${reason}` : ""}.${pageError}${resume ? ` ${resume}` : ""}`,
      report.status === "complete" ? "ok" : undefined
    );
    await refreshCatalog();
  } catch (error) {
    const described = catalogErrorText(error);
    notice(
      `Discovery failed: ${described.text}${described.code ? ` [${described.code}]` : ""}`,
      "bad"
    );
  } finally {
    button.disabled = false;
    button.textContent = "Discover";
  }
}

function catalogSnapshotText(snapshot) {
  if (!snapshot) return "no snapshot";
  const ram = `${formatGB(snapshot.ram_budget_bytes || 0)} free RAM`;
  if (!snapshot.vram_budget_bytes) return ram;
  const kind = snapshot.vram_kind === "usable_cap"
    ? "usable VRAM"
    : snapshot.vram_kind === "free" ? "free VRAM" : "total VRAM";
  return `${ram} + ${formatGB(snapshot.vram_budget_bytes)} ${kind}`;
}

async function importCatalogEntry(id) {
  const path = window.prompt("Path to a local .gguf file for this catalog entry:");
  if (!path) return;
  try {
    const result = await api(`/v1/newton/catalog/${encodeURIComponent(id)}/import`, {
      method: "POST",
      body: JSON.stringify({ path }),
    });
    notice(`${result.model.name} imported.`, "ok");
    await Promise.all([refreshModels(), refreshCatalog(), loadFits()]);
  } catch (error) {
    const body = error.body || {};
    if (body.error?.code === "hardware_changed") {
      const run = body.run_snapshot || {};
      const now = body.current_snapshot || {};
      const when = run.captured_at ? new Date(Number(run.captured_at)).toLocaleTimeString() : "discovery";
      notice(
        `Import rejected: the fit used ${catalogSnapshotText(run)} at ${when}; now ${catalogSnapshotText(now)}. Re-discover or free memory.`,
        "bad"
      );
      return;
    }
    notice(`Import failed: ${error.message}`, "bad");
  }
}

async function openModelSheet() {
  $("model-sheet").hidden = false;
  await refreshModels();
  await Promise.all([loadFits(), refreshUsageFacts(), refreshDownloads(), refreshCatalog()]);
  $("model-search").focus();
  if (($("model-search").value || "").trim().length >= 2) queueHubSearch();
}

function closeModelSheet() {
  $("model-sheet").hidden = true;
  resetHubSearch();
  if (downloadTimer) {
    clearInterval(downloadTimer);
    downloadTimer = null;
  }
}

async function loadModelFromSheet(id) {
  const profile = $("model-fit-profile").value;
  const model = modelById(id);
  if (!model) return;
  notice(`Loading ${model.name} (${model.quantization || "?"}). This can take minutes.`);
  const buttons = document.querySelectorAll(`[data-load-model="${id}"]`);
  buttons.forEach((button) => {
    button.disabled = true;
    button.textContent = "Loading…";
  });
  try {
    await api("/v1/newton/load", {
      method: "POST",
      body: JSON.stringify({ model_id: id, profile }),
    });
    notice(`${model.name} loaded.`, "ok");
    await Promise.all([refreshEngine(), refreshModels(), refreshChatUsage(), refreshUsageFacts()]);
    renderModelList();
  } catch (error) {
    notice(`Load failed: ${error.message}`, "bad");
    buttons.forEach((button) => {
      button.disabled = false;
      button.textContent = "Load";
    });
  }
}

function onModelListClick(event) {
  const load = event.target.closest("[data-load-model]");
  if (load) {
    loadModelFromSheet(Number(load.dataset.loadModel));
    return;
  }
  const expand = event.target.closest("[data-expand-model]");
  if (expand) {
    const id = Number(expand.dataset.expandModel);
    if (sheetExpanded.has(id)) sheetExpanded.delete(id);
    else sheetExpanded.add(id);
    renderModelList();
  }
}

function numberOr(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

// Some models emit UTF-8 bytes that were read as Windows-1252, which shows
// "â€™" instead of "’". Reverse that once, and only when the markers are
// present, so normal text is never touched.
const CP1252_TO_BYTE = {
  0x20ac: 0x80, 0x201a: 0x82, 0x0192: 0x83, 0x201e: 0x84, 0x2026: 0x85,
  0x2020: 0x86, 0x2021: 0x87, 0x02c6: 0x88, 0x2030: 0x89, 0x0160: 0x8a,
  0x2039: 0x8b, 0x0152: 0x8c, 0x017d: 0x8e, 0x2018: 0x91, 0x2019: 0x92,
  0x201c: 0x93, 0x201d: 0x94, 0x2022: 0x95, 0x2013: 0x96, 0x2014: 0x97,
  0x02dc: 0x98, 0x2122: 0x99, 0x0161: 0x9a, 0x203a: 0x9b, 0x0153: 0x9c,
  0x017e: 0x9e, 0x0178: 0x9f,
};

function repairMojibake(text) {
  const source = String(text || "");
  if (!/(\u00c3|\u00c2)[\u0080-\u00bf]|â€|ðŸ|ï»¿/.test(source)) return source;
  const bytes = [];
  for (const character of source) {
    const code = character.codePointAt(0);
    if (code < 256) bytes.push(code);
    else if (CP1252_TO_BYTE[code] !== undefined) bytes.push(CP1252_TO_BYTE[code]);
    else return source;
  }
  try {
    const fixed = new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(bytes));
    return fixed.includes("\ufffd") ? source : fixed;
  } catch {
    return source;
  }
}

// ── attachments ──────────────────────────────────────────────────────
async function attachFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  let added = 0;
  for (const file of files) {
    if (chat.attachments.length >= MAX_ATTACHMENTS) {
      notice(`At most ${MAX_ATTACHMENTS} attachments.`, "bad");
      break;
    }
    const path = file.webkitRelativePath || file.name;
    if (chat.attachments.some((item) => item.path === path && item.size === file.size)) continue;
    const attachment = {
      id: `att-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      name: file.name,
      path,
      size: file.size,
      kind: "binary",
    };
    if ((file.type || "").startsWith("image/")) {
      attachment.kind = "image";
      attachment.url = URL.createObjectURL(file);
    } else if (isTextFile(file)) {
      try {
        attachment.text = (await file.text()).slice(0, MAX_TEXT_BYTES);
        attachment.kind = "text";
      } catch {
        attachment.kind = "binary";
      }
    }
    chat.attachments.push(attachment);
    added += 1;
  }
  renderAttachments();
  if (added) notice(`${added} file${added === 1 ? "" : "s"} attached.`);
}

function removeAttachment(id) {
  const index = chat.attachments.findIndex((item) => item.id === id);
  if (index < 0) return;
  const [removed] = chat.attachments.splice(index, 1);
  if (removed.url) URL.revokeObjectURL(removed.url);
  renderAttachments();
}

function attachmentContext(attachments) {
  if (!attachments.length) return "";
  const lines = attachments.map(
    (item) => `- ${item.path} (${formatBytes(item.size)}${item.kind === "image" ? ", image" : ""})`
  );
  const parts = [];
  let budget = MAX_CONTEXT_BYTES;
  for (const item of attachments) {
    if (item.kind !== "text" || !item.text || budget <= 0) continue;
    const chunk = item.text.slice(0, budget);
    budget -= chunk.length;
    parts.push(`--- ${item.path} ---\n${chunk}`);
  }
  const note = attachments.some((item) => item.kind === "image")
    ? "\n(Images are shown in the app. The loaded model reads text only.)"
    : "";
  return `Attached files:\n${lines.join("\n")}${note}${
    parts.length ? `\n\nFile contents:\n${parts.join("\n\n")}` : ""
  }`;
}

function renderAttachments() {
  const strip = $("attachments");
  const list = $("file-list");
  const items = chat.attachments;
  strip.hidden = !items.length;
  strip.innerHTML = items
    .map((item) => {
      const thumb = item.kind === "image" && item.url
        ? `<img src="${escapeHtml(item.url)}" alt="">`
        : "";
      return `<span class="attach" title="${escapeHtml(item.path)}">${thumb}<span>${escapeHtml(item.name)}</span><button type="button" data-remove-att="${escapeHtml(item.id)}" title="Remove">×</button></span>`;
    })
    .join("");
  if (!list) return;
  list.innerHTML = items.length
    ? items
        .map(
          (item) => `<div class="file-row">
            <span class="name" title="${escapeHtml(item.path)}">${escapeHtml(item.path)}</span>
            <span class="muted">${escapeHtml(formatBytes(item.size))}</span>
            <button type="button" class="ghost" data-preview-att="${escapeHtml(item.id)}">Preview</button>
            <button type="button" class="ghost" data-remove-att="${escapeHtml(item.id)}">Remove</button>
          </div>`
        )
        .join("")
    : '<p class="muted">No files attached. Use Files, Folder or Image in the composer, or drop files on it.</p>';
}

function onAttachmentClick(event) {
  const remove = event.target.closest("[data-remove-att]");
  if (remove) {
    removeAttachment(remove.dataset.removeAtt);
    return;
  }
  const preview = event.target.closest("[data-preview-att]");
  if (preview) previewAttachment(preview.dataset.previewAtt);
}

function previewAttachment(id) {
  const item = chat.attachments.find((entry) => entry.id === id);
  if (!item) return;
  if (item.kind === "image" && item.url) showPreviewImage(item.path, item.url);
  else if (item.kind === "text") showPreviewText(item.path, item.text);
  else notice("This file has no text preview. Images open in Preview.", "bad");
}

// ── markdown ─────────────────────────────────────────────────────────
function codeBlocks(text) {
  const blocks = [];
  const fence = /```([^\n]*)\n([\s\S]*?)```/g;
  let match;
  while ((match = fence.exec(String(text || "")))) {
    blocks.push({ lang: match[1].trim().toLowerCase(), code: match[2].replace(/\n$/, "") });
  }
  return blocks;
}

function inlineFormat(text) {
  return escapeHtml(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer">$1</a>');
}

function renderRichText(text) {
  const source = String(text || "").trim();
  if (!source) return "";
  return source
    .split(/\n{2,}/)
    .map((paragraph) => {
      const lines = paragraph.split("\n");
      if (lines.every((line) => /^\s*[-*]\s+/.test(line))) {
        return `<ul>${lines.map((line) => `<li>${inlineFormat(line.replace(/^\s*[-*]\s+/, ""))}</li>`).join("")}</ul>`;
      }
      if (lines.every((line) => /^\s*\d+[.)]\s+/.test(line))) {
        return `<ol>${lines.map((line) => `<li>${inlineFormat(line.replace(/^\s*\d+[.)]\s+/, ""))}</li>`).join("")}</ol>`;
      }
      if (lines.length === 1 && /^#{1,4}\s+/.test(lines[0])) {
        return `<h3>${inlineFormat(lines[0].replace(/^#{1,4}\s+/, ""))}</h3>`;
      }
      return `<p>${lines.map(inlineFormat).join("<br>")}</p>`;
    })
    .join("");
}

function codeBlockHtml(index, lang, code) {
  const actions = [];
  if (SHELL_LANGS.has(lang)) {
    actions.push(`<button class="small" type="button" data-code-action="run" data-block="${index}">Use in terminal</button>`);
  }
  if (lang === "html") {
    actions.push(`<button class="small" type="button" data-code-action="preview" data-block="${index}">Preview</button>`);
  }
  actions.push(`<button class="small" type="button" data-code-action="copy" data-block="${index}">Copy</button>`);
  return `<div class="code-block"><div class="code-head"><span>${escapeHtml(lang || "code")}</span><span class="row">${actions.join("")}</span></div><pre><code>${escapeHtml(code)}</code></pre></div>`;
}

function renderMarkdown(text) {
  const out = [];
  const source = String(text || "");
  const fence = /```([^\n]*)\n([\s\S]*?)```/g;
  let cursor = 0;
  let block = 0;
  let match;
  while ((match = fence.exec(source))) {
    out.push(renderRichText(source.slice(cursor, match.index)));
    out.push(codeBlockHtml(block, match[1].trim().toLowerCase(), match[2].replace(/\n$/, "")));
    block += 1;
    cursor = fence.lastIndex;
  }
  out.push(renderRichText(source.slice(cursor)));
  return out.join("");
}

// ── messages ─────────────────────────────────────────────────────────
function showsReadAloud(message) {
  return message?.role === "assistant";
}

function readAloudFooterMarkup() {
  return '<button type="button" class="msg-speak" aria-label="Read this answer aloud">' +
    '<span aria-hidden="true">🔊</span> Read aloud</button>';
}

function messageNode(message, index) {
  const wrap = document.createElement("div");
  wrap.className = `msg msg-${message.role}`;
  wrap.dataset.index = String(index);
  const avatar = document.createElement("div");
  avatar.className = "msg-avatar";
  avatar.textContent = message.role === "user" ? "U" : "N";
  const body = document.createElement("div");
  body.className = "msg-body";
  if (message.role === "user") {
    (message.attachments || []).forEach((item) => {
      const chip = document.createElement("span");
      chip.className = "msg-file";
      chip.textContent = item.path || item.name;
      body.appendChild(chip);
    });
    body.appendChild(document.createTextNode(message.content));
  } else {
    const text = repairMojibake(message.content);
    body.innerHTML = text ? renderMarkdown(text) : "";
  }
  if (showsReadAloud(message)) {
    const footer = document.createElement("div");
    footer.className = "msg-footer";
    footer.innerHTML = readAloudFooterMarkup();
    footer.querySelector(".msg-speak")?.addEventListener("click", (event) => {
      speakMessage(index, event.currentTarget);
    });
    wrap.append(avatar, body, footer);
  } else {
    wrap.append(avatar, body);
  }
  return wrap;
}

function appendMessage(message) {
  chat.messages.push(message);
  const index = chat.messages.length - 1;
  const node = messageNode(message, index);
  $("messages").appendChild(node);
  scrollMessages();
  return node;
}

function scrollMessages(force = true) {
  const box = $("messages");
  if (!box) return;
  if (force || box.scrollHeight - box.scrollTop - box.clientHeight < 240) {
    box.scrollTop = box.scrollHeight;
  }
}

function onMessageClick(event) {
  const chip = event.target.closest(".chip[data-suggest]");
  if (chip) {
    $("prompt").value = chip.dataset.suggest;
    $("prompt").focus();
    autoGrow();
    return;
  }
  const button = event.target.closest("[data-code-action]");
  if (!button) return;
  const holder = button.closest(".msg[data-index]");
  if (!holder) return;
  const message = chat.messages[Number(holder.dataset.index)];
  if (!message) return;
  const block = codeBlocks(message.content)[Number(button.dataset.block)];
  if (!block) return;
  const action = button.dataset.codeAction;
  if (action === "copy") copyText(block.code, "Code");
  else if (action === "run") {
    openWorkspace("terminal");
    $("terminal-cmd").value = block.code.split("\n")[0];
    $("terminal-cmd").focus();
  } else if (action === "preview") {
    showPreviewHtml("Preview from reply", block.code);
  }
}

// ── voice input and read aloud ──────────────────────────────────────
let micRecognition = null;
let micBase = "";
let micListening = false;
let micServerActive = false;
let micAbort = null;
let micListenToken = null;
let micStartTimer = null;
let voiceStopQueue = Promise.resolve();
let ttsEnabled = false;
let activeSpeakButton = null;
let serverSpeechTimer = null;
let speechAbort = null;

function voiceRecognition() {
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function newVoiceToken() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}

function browserSpeech() {
  return "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
}

function setupVoice() {
  const mic = $("mic");
  const read = $("tts-toggle");
  if (!mic || !read) return;
  mic.title = voiceRecognition()
    ? "Speak your message"
    : "Voice input - local speech";
  read.title = browserSpeech()
    ? "Read each answer aloud automatically"
    : "Read answers aloud - Windows speech";
  try {
    ttsEnabled = localStorage.getItem("newton.readAloud") === "1";
  } catch {
    ttsEnabled = false;
  }
  read.setAttribute("aria-pressed", String(ttsEnabled));
  read.classList.toggle("active", ttsEnabled);
  if (!voiceRecognition()) refreshVoiceStatus();
}

async function refreshVoiceStatus() {
  const mic = $("mic");
  if (!mic) return;
  try {
    const status = await api("/v1/newton/voice/status");
    const missing = [
      ...(status.missing_packages || []),
      ...Object.keys(status.import_errors || {}),
    ];
    if (status.ok) {
      mic.title = status.model?.ready
        ? "Voice input - local speech (ready)"
        : "Voice input - local speech (model will download)";
      return;
    }
    const detail = status.error || missing.join(", ");
    mic.title = `Voice input - local speech unavailable: ${detail || "check failed"}`;
  } catch {
    // The voice status is only a hint. Leave the current title in place.
  }
}

function setMicState(active) {
  const mic = $("mic");
  mic?.classList.toggle("active", active);
  mic?.setAttribute("aria-pressed", String(active));
}

async function startSystemMic() {
  if (micServerActive) return;
  micServerActive = true;
  const controller = new AbortController();
  const token = newVoiceToken();
  micAbort = controller;
  micListenToken = token;
  setMicState(true);
  notice("Listening... speak now.", "ok");
  try {
    await voiceStopQueue;
    if (micAbort !== controller) return;
    const result = await api("/v1/newton/voice/listen", {
      method: "POST",
      body: JSON.stringify({ token }),
      signal: controller.signal,
    });
    const transcript = String(result?.text || "").trim();
    if (!transcript) {
      notice("No speech heard.", "bad");
      return;
    }
    const prompt = $("prompt");
    const base = prompt.value.trim();
    prompt.value = `${base ? `${base} ` : ""}${transcript}`;
    autoGrow();
    prompt.focus();
  } catch (error) {
    if (error.name !== "AbortError") {
      notice(`Voice input: ${error.message}`, "bad");
    }
  } finally {
    if (micAbort === controller) {
      micServerActive = false;
      micAbort = null;
      micListenToken = null;
      setMicState(false);
    }
  }
}

function toggleMic() {
  const mic = $("mic");
  if (!mic) return;
  if (micListening || micServerActive) {
    stopMic();
    return;
  }
  const Recognition = voiceRecognition();
  if (!Recognition) {
    startSystemMic();
    return;
  }
  micBase = $("prompt").value.trim();
  micRecognition = new Recognition();
  micRecognition.lang = navigator.language || "en-US";
  micRecognition.continuous = false;
  micRecognition.interimResults = true;
  micStartTimer = setTimeout(() => {
    if (!micListening && micRecognition) {
      stopMic();
      startSystemMic();
    }
  }, 2500);
  micRecognition.onstart = () => {
    if (micStartTimer) {
      clearTimeout(micStartTimer);
      micStartTimer = null;
    }
    micListening = true;
    setMicState(true);
  };
  micRecognition.onresult = (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i += 1) {
      transcript += event.results[i][0].transcript;
    }
    const prompt = $("prompt");
    prompt.value = `${micBase ? `${micBase} ` : ""}${transcript.trimStart()}`;
    autoGrow();
    prompt.focus();
  };
  micRecognition.onerror = (event) => {
    const failed = Boolean(event.error && event.error !== "aborted");
    stopMic();
    if (failed) {
      notice(`Voice input: ${event.error}. Using Windows speech.`, "bad");
      startSystemMic();
    }
  };
  micRecognition.onend = () => {
    micListening = false;
    micRecognition = null;
    if (!micServerActive) setMicState(false);
  };
  try {
    micRecognition.start();
  } catch (error) {
    notice(`Voice input: ${error.message}. Using Windows speech.`, "bad");
    stopMic();
    startSystemMic();
  }
}

function stopMic() {
  const wasServer = micServerActive;
  const token = micListenToken;
  if (micStartTimer) {
    clearTimeout(micStartTimer);
    micStartTimer = null;
  }
  if (micRecognition) {
    try {
      micRecognition.stop();
    } catch {
      // The browser may already have stopped it.
    }
  }
  micRecognition = null;
  micListening = false;
  if (micAbort) {
    micAbort.abort();
    micAbort = null;
  }
  micServerActive = false;
  micListenToken = null;
  if (wasServer) stopServerVoice(token);
  setMicState(false);
}

function plainSpeech(text) {
  return String(text || "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/[*_~]{1,3}([^*_~]+)[*_~]{1,3}/g, "$1")
    .replace(/^\s*[-*]\s+/gm, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 6000);
}

function clearSpeaking() {
  if (serverSpeechTimer) {
    clearTimeout(serverSpeechTimer);
    serverSpeechTimer = null;
  }
  activeSpeakButton?.classList.remove("speaking");
  $("tts-toggle")?.classList.remove("speaking");
  activeSpeakButton = null;
}

function markSpeaking(button) {
  clearSpeaking();
  activeSpeakButton = button || $("tts-toggle");
  activeSpeakButton?.classList.add("speaking");
}

function stopServerVoice(listenToken = null) {
  voiceStopQueue = voiceStopQueue.then(async () => {
    try {
      await api("/v1/newton/voice/stop", {
        method: "POST",
        ...(listenToken ? { body: JSON.stringify({ listen_token: listenToken }) } : {}),
      });
    } catch {
      // A later start must not skip its stop because this one failed.
    }
  });
  return voiceStopQueue;
}

function stopSpeech(stopServer = true) {
  if (speechAbort) {
    speechAbort.abort();
    speechAbort = null;
  }
  clearSpeaking();
  if (browserSpeech()) window.speechSynthesis.cancel();
  if (stopServer) stopServerVoice();
}

async function speakViaServer(clean, button) {
  if (speechAbort) speechAbort.abort();
  const controller = new AbortController();
  speechAbort = controller;
  markSpeaking(button);
  try {
    const result = await api("/v1/newton/voice/speak", {
      method: "POST",
      body: JSON.stringify({ text: clean }),
      signal: controller.signal,
    });
    if (speechAbort !== controller) return;
    if (!result?.started) {
      clearSpeaking();
      return;
    }
    const words = clean.split(/\s+/).filter(Boolean).length;
    const wait = Math.max(2000, Math.min(180000, Math.round(words * 360) + 800));
    serverSpeechTimer = setTimeout(() => {
      serverSpeechTimer = null;
      clearSpeaking();
    }, wait);
  } catch (error) {
    if (error.name === "AbortError" || speechAbort !== controller) return;
    clearSpeaking();
    notice(`Read aloud failed: ${error.message}`, "bad");
  } finally {
    if (speechAbort === controller) speechAbort = null;
  }
}

function speakText(text, button = null) {
  const clean = plainSpeech(text);
  if (!clean) return;
  stopSpeech(false);
  if (!browserSpeech()) {
    speakViaServer(clean, button);
    return;
  }
  const voices = window.speechSynthesis.getVoices();
  if (!voices.length) {
    let settled = false;
    const finish = (useBrowser) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      window.speechSynthesis.removeEventListener("voiceschanged", onVoices);
      if (useBrowser) speakText(clean, button);
      else speakViaServer(clean, button);
    };
    const onVoices = () => finish(true);
    const timer = setTimeout(() => finish(false), 900);
    window.speechSynthesis.addEventListener("voiceschanged", onVoices);
    return;
  }
  const utterance = new SpeechSynthesisUtterance(clean);
  utterance.lang = document.documentElement.lang || navigator.language || "en-US";
  utterance.rate = 1;
  const voice = voices.find((item) =>
    item.lang && item.lang.toLowerCase().startsWith(utterance.lang.slice(0, 2).toLowerCase())
  );
  if (voice) utterance.voice = voice;
  markSpeaking(button);
  utterance.onend = clearSpeaking;
  utterance.onerror = (event) => {
    if (event.error === "canceled" || event.error === "interrupted") clearSpeaking();
    else speakViaServer(clean, button);
  };
  window.speechSynthesis.speak(utterance);
}

function speakMessage(index, button) {
  if (button?.classList.contains("speaking")) {
    stopSpeech();
    return;
  }
  const message = chat.messages[index];
  if (message?.role === "assistant") speakText(message.content, button);
}

function toggleTts() {
  ttsEnabled = !ttsEnabled;
  try {
    localStorage.setItem("newton.readAloud", ttsEnabled ? "1" : "0");
  } catch {
    // The setting will last for this page only.
  }
  const toggle = $("tts-toggle");
  toggle?.setAttribute("aria-pressed", String(ttsEnabled));
  toggle?.classList.toggle("active", ttsEnabled);
  if (!ttsEnabled) {
    stopSpeech();
    return;
  }
  const last = [...chat.messages].reverse().find((message) => message.role === "assistant");
  if (last) speakText(last.content);
}

function loadChatSessions() {
  try {
    const raw = JSON.parse(localStorage.getItem(CHAT_STORE_KEY) || "[]");
    if (!Array.isArray(raw)) return [];
    return raw
      .filter((session) => session && typeof session.id === "string" && Array.isArray(session.messages))
      .map((session) => ({
        id: session.id,
        title: String(session.title || "Chat").slice(0, 80),
        updatedAt: Number(session.updatedAt) || 0,
        messages: session.messages
          .filter((message) =>
            message &&
            (message.role === "user" || message.role === "assistant") &&
            typeof message.content === "string"
          )
          .map((message) => ({ role: message.role, content: message.content })),
      }))
      .filter((session) => session.messages.some((message) => message.role === "user"))
      .sort((first, second) => second.updatedAt - first.updatedAt)
      .slice(0, MAX_CHAT_SESSIONS);
  } catch {
    return [];
  }
}

function persistChatSessions() {
  try {
    localStorage.setItem(CHAT_STORE_KEY, JSON.stringify(chatSessions));
  } catch {
    // The session list will last for this page only.
  }
}

function chatTitle() {
  const first = chat.messages.find((message) => message.role === "user" && message.content.trim());
  if (!first) return "New chat";
  const text = first.content.trim().replace(/\s+/g, " ");
  return text.length > 58 ? `${text.slice(0, 58)}…` : text;
}

function saveCurrentChat() {
  if (!chat.messages.some((message) => message.role === "user")) return;
  if (!activeChatId) activeChatId = `chat-${Date.now().toString(36)}`;
  const messages = chat.messages
    .filter((message) => message.content && message.content.trim())
    .map((message) => ({ role: message.role, content: message.content }));
  const session = {
    id: activeChatId,
    title: chatTitle(),
    messages,
    updatedAt: Date.now(),
  };
  chatSessions = [session, ...chatSessions.filter((item) => item.id !== activeChatId)].slice(
    0,
    MAX_CHAT_SESSIONS
  );
  persistChatSessions();
  renderSideCards();
}

function formatSessionTime(value) {
  const date = new Date(value || Date.now());
  const today = new Date();
  if (date.toDateString() === today.toDateString()) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString([], { month: "short", day: "numeric" });
}

function sideFact(label, value) {
  const row = document.createElement("div");
  row.className = "side-fact";
  const key = document.createElement("span");
  key.textContent = label;
  const text = document.createElement("strong");
  text.textContent = value;
  text.title = value;
  row.append(key, text);
  return row;
}

function renderSideCards() {
  const chats = $("side-chats");
  if (!chats) return;
  chats.replaceChildren();
  if (!chatSessions.length) {
    const empty = document.createElement("p");
    empty.className = "side-empty";
    empty.textContent = "No saved chats yet.";
    chats.append(empty);
  }
  chatSessions.forEach((session) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "side-item";
    button.dataset.chat = session.id;
    if (session.id === activeChatId) button.classList.add("active");
    const title = document.createElement("span");
    title.className = "side-item-title";
    title.textContent = session.title;
    const meta = document.createElement("span");
    meta.className = "side-item-meta";
    const turns = session.messages.filter((message) => message.role === "user").length;
    meta.textContent = `${turns} message${turns === 1 ? "" : "s"} · ${formatSessionTime(session.updatedAt)}`;
    button.append(title, meta);
    chats.append(button);
  });

  const work = $("side-work");
  if (work) {
    const pane = currentPane ? currentPane[0].toUpperCase() + currentPane.slice(1) : "Closed";
    const workspace = $("workspace");
    work.replaceChildren(
      sideFact("Model", loadedModelName || "No model"),
      sideFact("Engine", engineState || "unknown"),
      sideFact("Messages", String(chat.messages.filter((message) => message.role === "user").length)),
      sideFact("Workspace", workspace && !workspace.hidden ? pane : "Closed")
    );
  }

  const history = $("side-history");
  if (history) {
    history.replaceChildren();
    const recent = terminalHistory.slice(-5).reverse();
    if (!recent.length) {
      const empty = document.createElement("p");
      empty.className = "side-empty";
      empty.textContent = "No terminal commands yet.";
      history.append(empty);
    }
    recent.forEach((command) => {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "side-item";
      item.dataset.cmd = command;
      item.textContent = command;
      history.append(item);
    });
  }
}

function loadChatSession(id) {
  const session = chatSessions.find((item) => item.id === id);
  if (!session) return;
  stopSpeech();
  if (micListening) stopMic();
  chat.messages.forEach((message) =>
    (message.attachments || []).forEach((item) => item.url && URL.revokeObjectURL(item.url))
  );
  chat.attachments.forEach((item) => item.url && URL.revokeObjectURL(item.url));
  chat.messages = session.messages.map((message) => ({
    role: message.role,
    content: message.content,
  }));
  chat.attachments = [];
  activeChatId = session.id;
  const box = $("messages");
  box.replaceChildren();
  chat.messages.forEach((message, index) => box.appendChild(messageNode(message, index)));
  $("chat-title").textContent = session.title;
  $("prompt").value = "";
  autoGrow();
  renderAttachments();
  refreshChatMeta();
  scrollMessages();
  renderSideCards();
}

function newChat() {
  saveCurrentChat();
  activeChatId = null;
  stopSpeech();
  stopMic();
  chat.messages.forEach((message) =>
    (message.attachments || []).forEach((item) => item.url && URL.revokeObjectURL(item.url))
  );
  chat.attachments.forEach((item) => item.url && URL.revokeObjectURL(item.url));
  chat.messages = [];
  chat.attachments = [];
  $("messages").innerHTML = EMPTY_STATE;
  $("chat-title").textContent = "New chat";
  $("prompt").value = "";
  autoGrow();
  renderAttachments();
  refreshChatMeta();
  renderSideCards();
}

async function sendChat() {
  stopSpeech();
  if (micListening || micServerActive) stopMic();
  const promptInput = $("prompt");
  const prompt = promptInput.value.trim();
  if (chatBusy) return;
  if (!prompt && !chat.attachments.length) return;
  const attachments = chat.attachments.slice();
  const display = prompt || "Please review the attached files.";
  const empty = $("chat-empty");
  if (empty) empty.remove();
  appendMessage({ role: "user", content: display, attachments });
  promptInput.value = "";
  autoGrow();
  chat.attachments = [];
  renderAttachments();

  const history = chat.messages.slice(-MAX_HISTORY).map((message) => ({
    role: message.role,
    content: message.content,
  }));
  const context = attachmentContext(attachments);
  if (context) {
    const last = history[history.length - 1];
    last.content = `${last.content}\n\n${context}`;
  }

  chatBusy = true;
  $("send").disabled = true;
  $("cancel").hidden = false;
  if ($("chat-title").textContent === "New chat") {
    $("chat-title").textContent = display.slice(0, 48) + (display.length > 48 ? "…" : "");
  }

  const assistant = { role: "assistant", content: "" };
  const node = appendMessage(assistant);
  const body = node.querySelector(".msg-body");
  body.classList.add("typing");
  refreshChatMeta();

  try {
    const payload = {
      messages: history,
      stream: true,
      max_tokens: Math.min(32768, Math.max(1, Math.round(numberOr($("chat-max").value, 8192)))),
      temperature: Math.min(2, Math.max(0, numberOr($("chat-temp").value, 0.7))),
    };
    if ($("chat-profile").value) payload.profile_id = $("chat-profile").value;
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const text = await response.text();
      let message = `${response.status} ${response.statusText}`;
      try {
        const parsed = JSON.parse(text);
        message = parsed?.error?.message || message;
      } catch {
        // Keep the status text.
      }
      throw new Error(message);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finished = false;
    let started = false;
    while (!finished) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let index;
      while ((index = buffer.indexOf("\n\n")) >= 0) {
        const event = buffer.slice(0, index);
        buffer = buffer.slice(index + 2);
        for (const line of event.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") {
            finished = true;
            break;
          }
          let chunk;
          try {
            chunk = JSON.parse(data);
          } catch {
            continue;
          }
          if (chunk.error) throw new Error(chunk.error.message || "stream error");
          const delta = chunk.choices?.[0]?.delta?.content;
          if (delta) {
            if (!started) {
              started = true;
              node.querySelector(".msg-body").classList.remove("typing");
            }
            assistant.content += delta;
            node.querySelector(".msg-body").textContent = assistant.content;
            scrollMessages(false);
          }
        }
      }
    }
    if (!assistant.content.trim()) assistant.content = "(The model returned no text.)";
    assistant.content = repairMojibake(assistant.content);
    body.classList.remove("typing");
    node.querySelector(".msg-body").innerHTML = renderMarkdown(assistant.content);
    scrollMessages();
    handleReplyArtifacts(assistant.content);
  } catch (error) {
    body.classList.remove("typing");
    const message = error.message || "request failed";
    assistant.content = `Newton could not answer. ${message}`;
    node.querySelector(".msg-body").innerHTML = renderMarkdown(assistant.content);
    notice(`Chat failed: ${message}`, "bad");
  } finally {
    if (ttsEnabled && assistant.content) speakText(assistant.content);
    chatBusy = false;
    saveCurrentChat();
    $("send").disabled = false;
    $("cancel").hidden = true;
    refreshChatMeta();
    await Promise.all([refreshEngine(), refreshTelemetry()]);
  }
}

function handleReplyArtifacts(text) {
  const blocks = codeBlocks(text);
  const html = blocks.find((block) => block.lang === "html");
  const shell = blocks.find((block) => SHELL_LANGS.has(block.lang));
  if (html) {
    showPreviewHtml("Preview from reply", html.code);
  } else if (shell) {
    openWorkspace("terminal", false);
  }
}

// ── workspace: terminal, preview, files ──────────────────────────────
function openWorkspace(pane, focus = true) {
  const aside = $("workspace");
  aside.hidden = false;
  $("chat-shell").classList.add("has-workspace");
  currentPane = pane;
  aside.querySelectorAll(".ws-tab").forEach((button) => {
    button.classList.toggle("active", button.dataset.ws === pane);
  });
  aside.querySelectorAll(".ws-pane").forEach((element) => {
    element.hidden = element.id !== `ws-${pane}`;
  });
  if (pane === "terminal" && focus) $("terminal-cmd").focus();
  if (pane === "files") renderAttachments();
  scrollMessages();
  renderSideCards();
}

function closeWorkspace() {
  $("workspace").hidden = true;
  $("chat-shell").classList.remove("has-workspace");
  renderSideCards();
}

function toggleWorkspace(pane) {
  if (!$("workspace").hidden && currentPane === pane) closeWorkspace();
  else openWorkspace(pane);
}

function termPrint(text, kind) {
  if (!text) return;
  const pre = $("terminal-out");
  const span = document.createElement("span");
  if (kind) span.className = `term-${kind}`;
  span.textContent = String(text).endsWith("\n") ? String(text) : `${text}\n`;
  pre.appendChild(span);
  pre.scrollTop = pre.scrollHeight;
}

async function terminalRequest(text) {
  const body = JSON.stringify({ command: text });
  try {
    return await api("/v1/newton/terminal/run", { method: "POST", body });
  } catch (error) {
    if (error.body?.code === "terminal_locked") {
      // The engine restarted after this page loaded: get a fresh session
      // cookie, then try once more.
      await fetch("/", { cache: "no-store", credentials: "same-origin" });
      return api("/v1/newton/terminal/run", { method: "POST", body });
    }
    throw error;
  }
}

async function runTerminal(command) {
  const text = String(command || "").trim();
  if (!text) return;
  openWorkspace("terminal");
  terminalHistory.push(text);
  terminalCursor = terminalHistory.length;
  termPrint(`$ ${text}`, "cmd");
  renderSideCards();
  try {
    const result = await terminalRequest(text);
    if (result.output) termPrint(result.output);
    const verdict = result.timed_out
      ? "timed out"
      : `exit ${result.exit_code === null || result.exit_code === undefined ? "?" : result.exit_code}`;
    termPrint(`[${verdict} · ${result.duration_ms} ms · ${result.cwd}]`, result.ok ? "meta" : "err");
  } catch (error) {
    termPrint(`[error] ${error.message}`, "err");
  }
}

function terminalHistoryKey(event) {
  if (!terminalHistory.length) return;
  if (event.key === "ArrowUp") {
    event.preventDefault();
    terminalCursor = Math.max(0, terminalCursor - 1);
    $("terminal-cmd").value = terminalHistory[terminalCursor] || "";
  } else if (event.key === "ArrowDown") {
    event.preventDefault();
    terminalCursor = Math.min(terminalHistory.length, terminalCursor + 1);
    $("terminal-cmd").value = terminalHistory[terminalCursor] || "";
  }
}

function hidePreviewParts() {
  $("preview-frame").hidden = true;
  $("preview-image").hidden = true;
  $("preview-text").hidden = true;
  $("preview-image").removeAttribute("src");
  $("preview-frame").removeAttribute("srcdoc");
}

function showPreviewHtml(name, html) {
  hidePreviewParts();
  $("preview-name").textContent = name || "Preview";
  $("preview-frame").srcdoc = html;
  $("preview-frame").hidden = false;
  previewState = { kind: "html", name: name || "Preview", html, text: "", url: "" };
  openWorkspace("preview", false);
}

function showPreviewText(name, text) {
  hidePreviewParts();
  $("preview-name").textContent = name || "Preview";
  $("preview-text").textContent = text || "";
  $("preview-text").hidden = false;
  previewState = { kind: "text", name: name || "Preview", html: "", text: text || "", url: "" };
  openWorkspace("preview", false);
}

function showPreviewImage(name, url) {
  hidePreviewParts();
  $("preview-name").textContent = name || "Image";
  $("preview-image").src = url;
  $("preview-image").hidden = false;
  previewState = { kind: "image", name: name || "Image", html: "", text: "", url };
  openWorkspace("preview", false);
}

function refreshPreview() {
  if (previewState.kind === "html") $("preview-frame").srcdoc = previewState.html;
  else if (previewState.kind === "text") $("preview-text").textContent = previewState.text;
  else if (previewState.kind === "image") $("preview-image").src = previewState.url;
}

// ── connections ──────────────────────────────────────────────────────
function connectInfo() {
  const origin = typeof location !== "undefined" ? location.origin : "http://127.0.0.1:8422";
  return {
    base: `${origin}/v1`,
    model: loadedModelName || models[0]?.name || "newton-model",
  };
}

async function refreshConnect() {
  if (!models.length) {
    try {
      models = await api("/v1/newton/models");
    } catch {
      // The facts below still work.
    }
  }
  const { base, model } = connectInfo();
  const facts = [
    ["Base URL", base],
    ["Model", model],
    ["Same computer", "no API key needed"],
    ["Other computers", "send the NEWTON_API_TOKEN value"],
  ];
  $("connect-facts").className = "kv";
  $("connect-facts").innerHTML = facts
    .map(([key, value]) => `<div><span>${escapeHtml(key)}</span><strong>${escapeHtml(value)}</strong></div>`)
    .join("");
  $("snippet-curl").textContent = `curl ${base}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer <token>" \\\n  -d '{"model": ${JSON.stringify(model)}, "messages": [{"role": "user", "content": "Hello"}], "stream": false}'`;
  $("snippet-python").textContent = `from openai import OpenAI\n\nclient = OpenAI(base_url="${base}", api_key="<token>")\nreply = client.chat.completions.create(\n    model=${JSON.stringify(model)},\n    messages=[{"role": "user", "content": "Hello"}],\n)\nprint(reply.choices[0].message.content)`;
  $("snippet-env").textContent = `OPENAI_BASE_URL=${base}\nOPENAI_API_KEY=<token>\nNEWTON_MODEL=${model}`;
}

async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    notice(`${label} copied.`, "ok");
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    document.execCommand("copy");
    area.remove();
    notice(`${label} copied.`, "ok");
  }
}

async function cancelRun() {
  try {
    const result = await api("/v1/newton/cancel", { method: "POST" });
    notice(`Cancelling ${result.cancelled} run(s).`, "ok");
  } catch (error) {
    notice(`Cancel failed: ${error.message}`, "bad");
  }
}

// ─── Telemetry ───────────────────────────────────────────────────────
function freeMemoryCell(ram, vram) {
  if (ram == null && vram == null) return "—";
  return `${ram == null ? "?" : formatGB(ram)} RAM / ${vram == null ? "?" : formatGB(vram)} VRAM`;
}

async function refreshTelemetry() {
  try {
    const [outcomes, runs, benchmarks, plans, restores] = await Promise.all([
      api("/v1/newton/plan-outcomes"),
      api("/v1/newton/runs"),
      api("/v1/newton/benchmarks"),
      api("/v1/newton/moe/plans"),
      api("/v1/newton/restore-events"),
    ]);

    fillTable(
      "outcomes",
      outcomes,
      [
        { label: "Time", cell: (row) => formatTime(row.finished_at || row.started_at) },
        { label: "Status", cell: statusCell },
        { label: "Outcome", key: "outcome" },
        { label: "Kind", key: "error_kind" },
        { label: "Stage", key: "stage" },
        { label: "Count", cell: countMethodCell },
        { label: "Cached", cell: promptCacheCell },
        { label: "Model", cell: (row) => (row.model_id ? `#${row.model_id}` : "—") },
        { label: "Variant", cell: (row) => row.variant_id || "—" },
        { label: "Free at admission", cell: (row) => freeMemoryCell(row.admission_free_ram_bytes, row.admission_free_vram_bytes) },
        { label: "Free at load", cell: (row) => freeMemoryCell(row.load_free_ram_bytes, row.load_free_vram_bytes) },
        { label: "Tokens", cell: (row) => `${row.prompt_tokens ?? "?"} → ${row.completion_tokens ?? "?"}` },
      ],
      "No plan outcomes yet."
    );

    fillTable(
      "runs",
      runs,
      [
        { label: "Time", cell: (row) => formatTime(row.created_at) },
        { label: "Model", cell: (row) => `#${row.model_id}` },
        { label: "Profile", cell: (row) => row.profile_id || "—" },
        { label: "Backend", key: "backend" },
        { label: "Tokens", cell: (row) => `${row.prompt_tokens} → ${row.completion_tokens}` },
        { label: "Tok/s", cell: (row) => (row.tokens_per_second ? row.tokens_per_second.toFixed(1) : "—") },
        { label: "TTFT", cell: (row) => (row.time_to_first_token_ms != null ? `${row.time_to_first_token_ms} ms` : "—") },
        { label: "Finish", key: "finish_reason" },
      ],
      "No runs yet."
    );

    fillTable(
      "benchmarks",
      benchmarks,
      [
        { label: "Time", cell: (row) => formatTime(row.created_at) },
        { label: "Model", cell: (row) => `#${row.model_id}` },
        { label: "Tok/s", cell: (row) => row.tokens_per_second.toFixed(1) },
        { label: "Prompt", cell: (row) => row.prompt_tokens ?? "—" },
        { label: "Completion", cell: (row) => row.completion_tokens ?? "—" },
        { label: "VRAM peak", cell: (row) => formatBytes(row.vram_peak_bytes) },
      ],
      "No benchmarks yet."
    );

    fillTable(
      "moe",
      plans,
      [
        { label: "Time", cell: (row) => formatTime(row.created_at) },
        { label: "Model", cell: (row) => `#${row.model_id}` },
        { label: "Mode", key: "mode" },
        { label: "Cap", key: "cap" },
        { label: "Budget", cell: (row) => formatBytes(row.budget_vram_bytes) },
        { label: "Sent", cell: (row) => (row.sent_to_backend ? "yes" : "no") },
        { label: "Enforcement", key: "enforcement" },
      ],
      "No MoE plans yet."
    );

    fillTable(
      "restores",
      restores,
      [
        { label: "Time", cell: (row) => formatTime(row.created_at) },
        { label: "Model", cell: (row) => (row.model_id ? `#${row.model_id}` : "—") },
        { label: "Variant", cell: (row) => row.variant_id || "—" },
        { label: "Reason", key: "reason", wrap: true },
        { label: "Ledger", key: "ledger_state" },
        { label: "Expected", cell: (row) => shortHash(row.expected_sha256) },
        { label: "Actual", cell: (row) => maybe(row.actual_sha256, shortHash) },
      ],
      "No restore events."
    );
  } catch (error) {
    $("outcomes").querySelector("tbody").innerHTML =
      `<tr><td class="empty" colspan="10">${escapeHtml(error.message)}</td></tr>`;
  }
}

// ─── Tabs and boot ───────────────────────────────────────────────────
const LOADERS = {
  chat: () => Promise.all([refreshProfiles(), refreshChatMeta()]),
  overview: () => Promise.all([refreshHardware(), refreshBackends(), refreshScheduler(), refreshDelta()]),
  models: () => Promise.all([refreshModels(), refreshOpenAiModels(), refreshProfiles()]),
  schedule: () => Promise.all([refreshProfiles(), refreshVirtuals()]),
  telemetry: () => refreshTelemetry(),
  connect: () => Promise.all([refreshConnect(), refreshModels()]),
};

function showTab(name) {
  document.querySelectorAll(".tab").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === name);
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${name}`);
  });
  const load = LOADERS[name];
  if (load) load();
}

function wireChat() {
  $("composer").addEventListener("submit", (event) => {
    event.preventDefault();
    sendChat();
  });
  $("cancel").addEventListener("click", cancelRun);
  $("chat-new").addEventListener("click", newChat);
  chatSessions = loadChatSessions();
  $("side-new-chat").addEventListener("click", newChat);
  $("side-chats").addEventListener("click", (event) => {
    const item = event.target.closest("[data-chat]");
    if (item) loadChatSession(item.dataset.chat);
  });
  document.querySelectorAll("[data-side-pane]").forEach((button) => {
    button.addEventListener("click", () => openWorkspace(button.dataset.sidePane));
  });
  $("side-history").addEventListener("click", (event) => {
    const item = event.target.closest("[data-cmd]");
    if (!item) return;
    openWorkspace("terminal");
    $("terminal-cmd").value = item.dataset.cmd;
    $("terminal-cmd").focus();
  });
  $("prompt").addEventListener("input", autoGrow);
  $("prompt").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendChat();
    }
  });
  $("attach-files").addEventListener("click", () => $("file-input").click());
  $("attach-folder").addEventListener("click", () => $("folder-input").click());
  $("attach-image").addEventListener("click", () => $("image-input").click());
  ["file-input", "folder-input", "image-input"].forEach((id) => {
    $(id).addEventListener("change", async (event) => {
      await attachFiles(event.target.files);
      event.target.value = "";
    });
  });
  const box = document.querySelector(".composer-box");
  box.addEventListener("dragover", (event) => {
    event.preventDefault();
    box.classList.add("dragging");
  });
  box.addEventListener("dragleave", () => box.classList.remove("dragging"));
  box.addEventListener("drop", async (event) => {
    event.preventDefault();
    box.classList.remove("dragging");
    await attachFiles(event.dataTransfer.files);
  });
  $("messages").addEventListener("click", onMessageClick);
  $("mic").addEventListener("click", toggleMic);
  $("tts-toggle").addEventListener("click", toggleTts);
  setupVoice();
  $("attachments").addEventListener("click", onAttachmentClick);
  $("file-list").addEventListener("click", onAttachmentClick);
  $("terminal-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const command = $("terminal-cmd").value;
    $("terminal-cmd").value = "";
    runTerminal(command);
  });
  $("terminal-cmd").addEventListener("keydown", terminalHistoryKey);
  $("toggle-terminal").addEventListener("click", () => toggleWorkspace("terminal"));
  $("toggle-preview").addEventListener("click", () => toggleWorkspace("preview"));
  $("toggle-files").addEventListener("click", () => toggleWorkspace("files"));
  $("ws-close").addEventListener("click", closeWorkspace);
  document.querySelectorAll(".ws-tab").forEach((button) => {
    button.addEventListener("click", () => openWorkspace(button.dataset.ws));
  });
  $("preview-refresh").addEventListener("click", refreshPreview);
  $("chat-model-btn").addEventListener("click", openModelSheet);
  $("browse-models").addEventListener("click", openModelSheet);
  $("sheet-close").addEventListener("click", closeModelSheet);
  $("model-sheet").addEventListener("click", (event) => {
    if (event.target === $("model-sheet")) closeModelSheet();
  });
  $("model-search").addEventListener("input", () => {
    renderModelList();
    queueHubSearch();
  });
  $("model-fit-profile").addEventListener("change", loadFits);
  $("model-refresh").addEventListener("click", async () => {
    await refreshModels();
    await Promise.all([loadFits(), refreshUsageFacts()]);
  });
  $("model-list").addEventListener("click", onModelListClick);
  $("hub-list").addEventListener("click", (event) => {
    const button = event.target.closest("[data-hub-download]");
    if (button) downloadHubRepo(button.dataset.hubDownload, button);
  });
  $("catalog-refresh").addEventListener("click", refreshCatalog);
  $("catalog-discover").addEventListener("click", discoverCatalog);
  $("catalog-list").addEventListener("click", (event) => {
    const button = event.target.closest("[data-import-catalog]");
    if (button) importCatalogEntry(button.dataset.importCatalog);
  });
  $("download-start").addEventListener("click", startDownload);
  $("download-clear").addEventListener("click", async () => {
    try {
      await api("/v1/newton/models/downloads", { method: "DELETE" });
      downloadDone.clear();
      await refreshDownloads();
    } catch (error) {
      notice(`Clear failed: ${error.message}`, "bad");
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !$("model-sheet").hidden) closeModelSheet();
  });
  $("copy-base").addEventListener("click", () => copyText(connectInfo().base, "Base URL"));
  $("copy-model").addEventListener("click", () => copyText(connectInfo().model, "Model"));
  document.querySelectorAll("[data-copy]").forEach((button) => {
    button.addEventListener("click", () => copyText($(button.dataset.copy).textContent, "Snippet"));
  });
  renderAttachments();
  autoGrow();
  renderSideCards();
}

if (typeof document !== "undefined") {
  document.querySelectorAll(".tab").forEach((button) => {
    button.addEventListener("click", () => showTab(button.dataset.tab));
  });

  $("switch").addEventListener("click", toggleEngine);
  $("unload").addEventListener("click", unloadModel);
  $("import-model").addEventListener("click", importModel);
  $("reload-models").addEventListener("click", refreshModels);
  $("reload-openai").addEventListener("click", refreshOpenAiModels);
  $("reload-hardware").addEventListener("click", refreshHardware);
  $("reload-backends").addEventListener("click", refreshBackends);
  $("reload-scheduler").addEventListener("click", refreshScheduler);
  $("reload-delta").addEventListener("click", refreshDelta);
  $("reload-telemetry").addEventListener("click", refreshTelemetry);
  $("preview").addEventListener("click", () => previewDialog(models[0]?.id || 1));
  $("reload-profiles").addEventListener("click", refreshProfiles);
  $("new-profile").addEventListener("click", () => profileDialog(null));
  $("reload-virtual").addEventListener("click", refreshVirtuals);
  $("new-virtual").addEventListener("click", () => virtualDialog(null));
  $("resolve").addEventListener("click", resolveDialog);
  $("add-route").addEventListener("click", routeDialog);
  $("modal-close").addEventListener("click", closeModal);
  wireChat();
  $("models-table").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-act]");
    if (!button) return;
    const id = Number(button.dataset.id);
    if (button.dataset.act === "load") loadDialog(id);
    else if (button.dataset.act === "preview") previewDialog(id);
    else if (button.dataset.act === "recommend") recommendModel(id);
    else if (button.dataset.act === "variant") variantDialog(id);
    else if (button.dataset.act === "reregister") reregisterDialog(id);
    else if (button.dataset.act === "archive") {
      const model = models.find((row) => row.id === id);
      if (model) archiveDialog(model);
    }
  });
  $("archived-table").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-act]");
    if (!button) return;
    if (button.dataset.act === "unarchive") unarchiveModel(Number(button.dataset.id));
  });
  $("refresh-verdicts").addEventListener("click", async () => {
    await refreshFitVerdicts(true);
    if (models.length) renderModelTables();
  });
  $("profiles-table").addEventListener("click", (event) => {
    const edit = event.target.closest("button[data-prof]");
    if (edit) {
      const profile = profiles.find((item) => item.id === edit.dataset.prof);
      if (profile) profileDialog(profile);
      return;
    }
    const remove = event.target.closest("button[data-delprof]");
    if (remove) deleteProfile(remove.dataset.delprof);
  });
  $("virtual-table").addEventListener("click", (event) => {
    const edit = event.target.closest("button[data-virt]");
    if (edit) {
      const virtual = virtuals.find((item) => item.id === edit.dataset.virt);
      if (virtual) virtualDialog(virtual);
      return;
    }
    const remove = event.target.closest("button[data-delvirt]");
    if (remove) deleteVirtual(remove.dataset.delvirt);
  });

  (async function boot() {
    await refreshEngine();
    await Promise.all([refreshModels(), refreshProfiles(), refreshVirtuals()]);
    showTab("chat");
    refreshChatMeta();
    refreshChatUsage();
    autoGrow();
  })();
  setInterval(refreshChatUsage, 15000);
  setInterval(refreshEngine, 2000);
  setInterval(() => {
    if ($("tab-telemetry").classList.contains("active")) refreshTelemetry();
  }, 5000);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    statusCell,
    countMethodCell,
    promptCacheCell,
    formatBytes,
    formatDuration,
    showsReadAloud,
    readAloudFooterMarkup,
    messageNode,
  };
}
