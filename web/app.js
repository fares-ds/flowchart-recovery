"use strict";

const el = id => document.getElementById(id);
const maxBytes = 10 * 1024 * 1024;
let engines = {};
let file = null;
let objectURL = "";
let busy = false;
let originalJSON = "";
let recoveredSource = "";
let detectionSummary = "";
let exampleSource = "";
let showingExample = true;
let previewVersion = 0;
let renderSerial = 0;
let editTimer;
let expandedURL = "";

if (window.mermaid) {
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: "strict",
    suppressErrorRendering: true,
    theme: "base",
    htmlLabels: false,
    themeVariables: {
      fontFamily: "Inter, system-ui, sans-serif",
      fontSize: "15px",
      primaryColor: "#eeeaff",
      primaryTextColor: "#332555",
      primaryBorderColor: "#8976c4",
      lineColor: "#79619f",
      background: "#faf9fe",
    },
    flowchart: { htmlLabels: false, curve: "linear", padding: 14, nodeSpacing: 24, rankSpacing: 28 },
  });
}

function message(text = "", error = false) {
  el("run-status").textContent = text;
  el("run-status").classList.toggle("error", error);
}

function syncControls() {
  const available = Boolean(engines[el("engine").value]?.available);
  el("recover").disabled = busy || !file || !available;
  el("example").disabled = busy || !available;
  el("engine").disabled = busy || !Object.values(engines).some(engine => engine.available);
  el("choose").disabled = busy;
  el("image-input").disabled = busy;
  el("source").readOnly = busy;
  el("recover-text").textContent = busy ? "Recovering…" : "Recover diagram";
  el("preview-panel").setAttribute("aria-busy", String(busy));
}

function engineName(key) {
  // Older local servers return the engine ID without a display name.
  return engines[key]?.name || ({ glm: "GLM-OCR", tesseract: "Tesseract" })[key] || key;
}

function showEngineNote() {
  const selected = el("engine").value;
  if (engines[selected]?.available) {
    el("engine-note").textContent = engines[selected].detail;
  } else {
    el("engine-note").textContent = engines.tesseract?.detail || "No local OCR engine is available.";
  }
}

async function loadCapabilities() {
  try {
    const response = await fetch("/api/capabilities");
    if (!response.ok) throw new Error();
    const info = await response.json();
    engines = info.engines;
    el("engine").replaceChildren();
    for (const [key, status] of Object.entries(engines)) {
      const name = engineName(key);
      const available = status.available;
      const label = key === "tesseract" && available ? name + " · fast" : name;
      const option = new Option(label + (available ? "" : " · unavailable"), key);
      option.disabled = !available;
      option.title = status.detail || "";
      el("engine").add(option);
    }
    if (info.default_ocr) el("engine").value = info.default_ocr;
    el("service").classList.add("connected");
    el("service-text").textContent = "Local API";
    showEngineNote();
  } catch {
    el("service-text").textContent = "API offline";
    el("engine").replaceChildren(new Option("Unavailable", ""));
    el("engine-note").textContent = "Start the local API and reload to check installed engines.";
  }
  syncControls();
}

function clearSyntaxError() {
  el("syntax-error").hidden = true;
  el("syntax-error").textContent = "";
  el("source").removeAttribute("aria-invalid");
}

function clearDiagram(note) {
  clearTimeout(editTimer);
  previewVersion++;
  el("diagram").replaceChildren();
  el("diagram-note").textContent = note;
  el("diagram-note").hidden = false;
  el("expand-diagram").disabled = true;
}

async function renderSVG(source) {
  if (!window.mermaid) throw new Error("The local Mermaid renderer could not load.");
  if (!source.trim()) throw new Error("Enter Mermaid source to preview the diagram.");
  const parsed = await mermaid.parse(source);
  if (!parsed.diagramType.startsWith("flowchart")) throw new Error("Use a Mermaid flowchart or graph declaration.");
  const scratch = document.createElement("div");
  scratch.className = "render-scratch";
  scratch.setAttribute("aria-hidden", "true");
  document.body.append(scratch);
  try {
    const id = "recovery-svg-" + (++renderSerial);
    const { svg } = await mermaid.render(id, source, scratch);
    const result = new DOMParser().parseFromString(svg, "image/svg+xml").documentElement;
    if (result.localName !== "svg") throw new Error("Could not read the rendered diagram.");
    // The preview is a static drawing. Strip interactive and embedded content.
    result.querySelectorAll("script, foreignObject, image, iframe, object, embed").forEach(node => node.remove());
    for (const link of result.querySelectorAll("a")) link.replaceWith(...link.childNodes);
    for (const node of [result, ...result.querySelectorAll("*")]) {
      for (const attr of [...node.attributes]) {
        if (/^on/i.test(attr.name) || (attr.localName === "href" && !attr.value.startsWith("#"))) {
          node.removeAttributeNode(attr);
        }
      }
    }
    return document.importNode(result, true);
  } finally {
    scratch.remove();
  }
}

async function updateDiagram(source, version) {
  try {
    const svg = await renderSVG(source);
    if (version !== previewVersion) return;
    el("diagram").replaceChildren(svg);
    el("diagram-note").hidden = true;
    el("expand-diagram").disabled = false;
    clearSyntaxError();
  } catch (error) {
    if (version !== previewVersion) return;
    const previous = Boolean(el("diagram").firstChild);
    const reason = String(error?.message || "Check the Mermaid syntax.").slice(0, 550);
    if (!previous) {
      el("diagram-note").textContent = "Diagram preview unavailable.";
      el("diagram-note").hidden = false;
    }
    if (!el("editor").hidden) {
      el("source").setAttribute("aria-invalid", "true");
      el("syntax-error").textContent = (previous ? "Showing the last valid diagram. " : "") + reason;
      el("syntax-error").hidden = false;
    }
  }
}

// Show only the nodes within the cropped area of the original example.
function forkExcerpt(source) {
  const excerptNodes = new Set(["n1", "n2", "n3"]);
  return source.split(/\r?\n/).filter(line => {
    if (line.startsWith("flowchart ")) return true;
    const node = line.trim().match(/^(n\d+)\[/);
    if (node) return excerptNodes.has(node[1]);
    const edge = line.trim().match(/^(n\d+) --> (n\d+)$/);
    return edge && excerptNodes.has(edge[1]) && excerptNodes.has(edge[2]);
  }).join("\n");
}

async function showExampleDetail() {
  const version = ++previewVersion;
  try {
    const response = await fetch("/example.mmd");
    if (!response.ok) throw new Error();
    exampleSource = await response.text();
    if (version === previewVersion) await updateDiagram(forkExcerpt(exampleSource), version);
  } catch {
    if (version === previewVersion) el("diagram-note").textContent = "The example preview could not load.";
  }
}

function acceptFile(candidateFiles) {
  if (busy) return false;
  if (candidateFiles.length !== 1) {
    message("Choose one screenshot at a time.", true);
    return false;
  }
  const candidate = candidateFiles[0];
  const supportedType = ["image/png", "image/jpeg"].includes(candidate.type.toLowerCase());
  if (!supportedType && (candidate.type || !/\.(png|jpe?g)$/i.test(candidate.name))) {
    message("Choose a PNG or JPEG screenshot.", true);
    return false;
  }
  if (candidate.size > maxBytes || candidate.size === 0) {
    message(candidate.size ? "This file exceeds the 10 MiB limit." : "This file is empty.", true);
    return false;
  }
  closeViewer();
  showingExample = false;
  file = candidate;
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = URL.createObjectURL(file);
  el("original").src = objectURL;
  el("original").alt = "Uploaded flowchart screenshot, " + file.name;
  el("image-frame").classList.remove("example-crop");
  el("choose-text").textContent = "Change image";
  el("drop-text").textContent = file.name;
  el("choose").setAttribute("aria-label", "Change image");
  el("preview-status").textContent = "Ready to recover";
  el("caption").textContent = file.name;
  originalJSON = "";
  recoveredSource = "";
  detectionSummary = "";
  el("source").value = "";
  el("editor").hidden = true;
  clearSyntaxError();
  clearDiagram("Run recovery to see the diagram.");
  message();
  syncControls();
  return true;
}

async function recover() {
  if (!file || busy || !engines[el("engine").value]?.available) return;
  const engine = el("engine").value;
  busy = true;
  syncControls();
  el("preview-status").textContent = "Recovering";
  message("Reading labels and tracing connections…");
  try {
    const form = new FormData();
    form.append("image", file);
    form.append("ocr", engine);
    const response = await fetch("/api/recover", { method: "POST", body: form });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === "string" ? error.detail : "Recovery failed (HTTP " + response.status + ").");
    }
    const { graph, mermaid: source } = await response.json();
    const nodeCount = graph.nodes.length;
    const edgeCount = graph.edges.length;
    originalJSON = JSON.stringify(graph, null, 2) + "\n";
    recoveredSource = source;
    el("source").value = source;
    el("editor").hidden = false;
    el("copy-text").textContent = "Copy Mermaid";
    clearSyntaxError();
    clearDiagram("Rendering diagram…");
    detectionSummary = "Detected " + nodeCount + (nodeCount === 1 ? " node · " : " nodes · ") + edgeCount + (edgeCount === 1 ? " edge" : " edges");
    el("preview-status").textContent = detectionSummary;
    el("caption").textContent = file.name + " · " + engineName(engine) + " · " + graph.image.width + " × " + graph.image.height + " px";
    message(nodeCount ? "Recovery complete." : "Recovery complete. No nodes were detected.");
    if (nodeCount) {
      await updateDiagram(source, ++previewVersion);
    } else {
      el("diagram-note").textContent = "No nodes detected. Add nodes in the Mermaid editor.";
    }
  } catch (error) {
    el("preview-status").textContent = originalJSON ? "Previous result" : "Recovery failed";
    message(error instanceof TypeError ? "Could not reach the local API. Check the server and try again." : error.message, true);
  } finally {
    busy = false;
    syncControls();
  }
}

async function runExample() {
  if (busy || !engines[el("engine").value]?.available) return;
  busy = true;
  syncControls();
  message("Opening the example screenshot…");
  try {
    const response = await fetch("/example.png");
    if (!response.ok) throw new Error("The example screenshot could not load.");
    const blob = await response.blob();
    busy = false;
    if (acceptFile([new File([blob], "test-branch-07-treatment.png", { type: "image/png" })])) {
      await recover();
    }
  } catch {
    message("The example screenshot could not load. Try again or choose a file.", true);
  } finally {
    busy = false;
    syncControls();
  }
}

function download(text, mime, extension) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  link.href = url;
  link.download = file.name.replace(/\.(png|jpe?g)$/i, "") + extension;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function copyMermaid() {
  try {
    await navigator.clipboard.writeText(el("source").value);
    el("copy-text").textContent = "Copied!";
    setTimeout(() => { el("copy-text").textContent = "Copy Mermaid"; }, 1500);
  } catch {
    el("source").focus();
    el("source").select();
    message("Mermaid source selected. Use your keyboard’s copy shortcut.");
  }
}

function closeViewer() {
  if (el("viewer").open) el("viewer").close();
}

function releaseExpandedImage() {
  el("viewer-content").replaceChildren();
  if (expandedURL) URL.revokeObjectURL(expandedURL);
  expandedURL = "";
}

async function expand(panel) {
  const isDiagram = panel === "diagram";
  const content = el("viewer-content");
  const title = isDiagram ? "Recovered diagram" : "Original screenshot";
  el("viewer-title").textContent = title;
  content.classList.toggle("diagram-view", isDiagram);
  el("viewer").setAttribute("aria-labelledby", "viewer-title");
  el("viewer").showModal();
  const image = new Image();
  image.alt = title;
  if (isDiagram) {
    content.textContent = "Rendering diagram…";
    try {
      const svg = showingExample ? await renderSVG(exampleSource) : el("diagram").firstElementChild;
      if (!el("viewer").open || el("viewer-title").textContent !== title) return;
      const xml = new XMLSerializer().serializeToString(svg);
      expandedURL = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml" }));
      image.src = expandedURL;
      image.width = Math.round(Math.max(300, svg.viewBox.baseVal.width * 1.35));
    } catch {
      content.textContent = "Could not expand the diagram.";
      return;
    }
  } else {
    image.src = el("original").src;
  }
  content.replaceChildren(image);
}

el("source").addEventListener("input", () => {
  clearTimeout(editTimer);
  const version = ++previewVersion;
  const draft = el("source").value;
  el("preview-status").textContent = draft === recoveredSource ? detectionSummary : "Edited draft";
  editTimer = setTimeout(() => updateDiagram(draft, version), 220);
});
el("choose").addEventListener("click", () => el("image-input").click());
el("image-input").addEventListener("change", event => {
  const files = event.currentTarget.files;
  if (files.length) acceptFile(files);
  event.currentTarget.value = "";
});
document.addEventListener("paste", event => {
  const files = event.clipboardData?.files;
  if (files?.length) {
    event.preventDefault();
    acceptFile(files);
  }
});
document.addEventListener("dragover", event => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = busy ? "none" : "copy";
});
el("choose").addEventListener("dragenter", () => el("choose").classList.add("dragging"));
el("choose").addEventListener("dragleave", () => el("choose").classList.remove("dragging"));
document.addEventListener("drop", event => {
  el("choose").classList.remove("dragging");
  if (!event.dataTransfer?.files.length) return;
  event.preventDefault();
  acceptFile(event.dataTransfer.files);
});
el("engine").addEventListener("change", () => { showEngineNote(); syncControls(); });
el("example").addEventListener("click", runExample);
el("recover").addEventListener("click", recover);
el("copy").addEventListener("click", copyMermaid);
el("download-mermaid").addEventListener("click", () => download(el("source").value, "text/plain;charset=utf-8", ".mmd"));
el("download-json").addEventListener("click", () => download(originalJSON, "application/json", ".json"));
el("expand-image").addEventListener("click", () => expand("image"));
el("expand-diagram").addEventListener("click", () => expand("diagram"));
el("close-viewer").addEventListener("click", closeViewer);
el("viewer").addEventListener("close", releaseExpandedImage);
el("viewer").addEventListener("click", event => { if (event.target === el("viewer")) closeViewer(); });
syncControls();
loadCapabilities();
showExampleDetail();
