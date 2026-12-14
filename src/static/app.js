(() => {
  "use strict";

  const form = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const askBtn = document.getElementById("ask-btn");
  const clearBtn = document.getElementById("clear-btn");
  const loadingBar = document.getElementById("loading-bar");
  const answerRegion = document.getElementById("answer-region");
  const healthPill = document.getElementById("health-pill");
  const chipButtons = document.querySelectorAll(".chip-btn");

  const emptyState = document.getElementById("empty-state");
  const errorState = document.getElementById("error-state");
  const errorCodeBadge = document.getElementById("error-code-badge");
  const errorDetail = document.getElementById("error-detail");
  const refusalState = document.getElementById("refusal-state");
  const refusalAnswer = document.getElementById("refusal-answer");
  const successState = document.getElementById("success-state");
  const answerText = document.getElementById("answer-text");
  const mathBox = document.getElementById("math-box");
  const mathSteps = document.getElementById("math-steps");
  const citationsList = document.getElementById("citations-list");
  const telemetryStrip = document.getElementById("telemetry-strip");
  const rawJsonPre = document.getElementById("raw-json-pre");

  const folioPageBadge = document.getElementById("folio-page-badge");
  const folioSectionLabel = document.getElementById("folio-section-label");
  const folioEmpty = document.getElementById("folio-empty");
  const folioRefusal = document.getElementById("folio-refusal");
  const folioEvidence = document.getElementById("folio-evidence");
  const folioFigureWrap = document.getElementById("folio-figure-wrap");
  const folioImage = document.getElementById("folio-image");
  const folioCaption = document.getElementById("folio-caption");
  const folioMarkdown = document.getElementById("folio-markdown");
  const statTables = document.getElementById("stat-tables");
  const statFigures = document.getElementById("stat-figures");
  const statChunks = document.getElementById("stat-chunks");

  let inFlight = false;
  let requestSeq = 0;
  let activeController = null;
  let activeEvidenceCards = [];

  function hideAllAnswerStates() {
    emptyState.hidden = true;
    errorState.hidden = true;
    refusalState.hidden = true;
    successState.hidden = true;
  }

  function hideAllFolioStates() {
    folioEmpty.hidden = true;
    folioRefusal.hidden = true;
    folioEvidence.hidden = true;
    folioPageBadge.hidden = true;
  }

  function setLoading(loading) {
    inFlight = loading;
    askBtn.disabled = loading;
    askBtn.textContent = loading ? "Searching book…" : "Ask the book";
    loadingBar.classList.toggle("is-active", loading);
    answerRegion.setAttribute("aria-busy", String(loading));
  }

  function showEmptyState() {
    hideAllAnswerStates();
    emptyState.hidden = false;
    hideAllFolioStates();
    folioEmpty.hidden = false;
    folioSectionLabel.textContent = "";
    activeEvidenceCards = [];
  }

  function showFatalError(errorCode, detail) {
    hideAllAnswerStates();
    errorCodeBadge.textContent = errorCode || "INTERNAL_ERROR";
    errorDetail.textContent = detail || "An unexpected error occurred.";
    errorState.hidden = false;
  }

  function renderEvidenceInFolio(index) {
    const card = activeEvidenceCards[index];
    if (!card) {
      return;
    }

    hideAllFolioStates();
    folioEvidence.hidden = false;
    folioPageBadge.hidden = false;
    folioPageBadge.textContent = `PDF p. ${card.page}`;
    folioSectionLabel.textContent = `${card.section}${card.label ? ` · ${card.label}` : ""}`;

    if (card.image_url) {
      folioFigureWrap.hidden = false;
      folioImage.src = card.image_url;
      folioImage.alt = `${card.label || card.section} from PDF page ${card.page}`;
      folioCaption.textContent = card.caption || "";
    } else {
      folioFigureWrap.hidden = true;
      folioImage.removeAttribute("src");
      folioImage.alt = "";
      folioCaption.textContent = "";
    }

    if (card.markdown_preview) {
      folioMarkdown.hidden = false;
      folioMarkdown.textContent = card.markdown_preview;
    } else if (!card.image_url) {
      folioMarkdown.hidden = false;
      folioMarkdown.textContent = card.caption || "Cited passage from Machine Learning Essentials.";
    } else {
      folioMarkdown.hidden = true;
      folioMarkdown.textContent = "";
    }

    const pills = citationsList.querySelectorAll(".citation-pill");
    pills.forEach((pill, pillIdx) => {
      pill.setAttribute("aria-pressed", String(pillIdx === index));
    });
  }

  function renderSuccess(data) {
    const sources = Array.isArray(data.sources) ? data.sources : [];
    const cards = Array.isArray(data.evidence_cards) ? data.evidence_cards : [];

    if (sources.length === 0) {
      hideAllAnswerStates();
      refusalAnswer.textContent =
        data.answer || "I don't know. That topic is not covered in Machine Learning Essentials.";
      refusalState.hidden = false;

      hideAllFolioStates();
      folioRefusal.hidden = false;
      folioSectionLabel.textContent = "Zero matching passages";
      activeEvidenceCards = [];
      return;
    }

    hideAllAnswerStates();
    successState.hidden = false;
    answerText.textContent = data.answer || "";

    const math = data.telemetry && data.telemetry.python_calculation;
    if (math && math.formatted_steps) {
      mathBox.hidden = false;
      mathSteps.textContent = math.formatted_steps;
    } else {
      mathBox.hidden = true;
      mathSteps.textContent = "";
    }

    citationsList.textContent = "";
    activeEvidenceCards = cards;

    sources.forEach((src, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "citation-pill";
      btn.setAttribute("aria-pressed", String(idx === 0));
      const labelPart = src.label ? ` · ${src.label}` : "";
      btn.textContent = `${src.section} · PDF p. ${src.page}${labelPart}`;
      btn.addEventListener("click", () => renderEvidenceInFolio(idx));
      citationsList.appendChild(btn);
    });

    const t = data.telemetry || {};
    telemetryStrip.textContent =
      `Latency: ${t.latency_ms ?? 0} ms · Prompt tokens: ${t.prompt_tokens ?? 0}` +
      ` · Completion tokens: ${t.completion_tokens ?? 0} · LLM calls: ${t.llm_calls ?? 0}`;

    const askPayload = {
      answer: data.answer,
      sources,
    };
    rawJsonPre.textContent = JSON.stringify(askPayload, null, 2);

    if (activeEvidenceCards.length > 0) {
      renderEvidenceInFolio(0);
    } else {
      hideAllFolioStates();
      folioEmpty.hidden = false;
    }
  }

  async function submitQuestion(rawQuestion) {
    if (inFlight) {
      return;
    }
    const question = rawQuestion.trim();
    if (!question) {
      showFatalError("EMPTY_QUESTION", "Enter a question about the textbook before submitting.");
      return;
    }

    const mySeq = ++requestSeq;
    activeController = new AbortController();
    setLoading(true);
    try {
      const resp = await fetch("/api/ask-detail", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
        signal: activeController.signal,
      });
      if (mySeq !== requestSeq) {
        return;
      }
      const rawText = await resp.text();
      let data = null;
      try {
        data = rawText ? JSON.parse(rawText) : null;
      } catch (_parseErr) {
        data = null;
      }
      if (!resp.ok) {
        const code = (data && data.error_code) || `HTTP_${resp.status}`;
        const detail =
          (data && data.detail) || `Server returned HTTP ${resp.status} while answering.`;
        showFatalError(code, detail);
        return;
      }
      if (!data) {
        showFatalError("INTERNAL_ERROR", "Received an empty response from the server.");
        return;
      }
      renderSuccess(data);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      if (mySeq !== requestSeq) {
        return;
      }
      showFatalError(
        "LLM_UPSTREAM_ERROR",
        "Could not reach the Study Desk API server. Check that uvicorn is running."
      );
    } finally {
      if (mySeq === requestSeq) {
        activeController = null;
        setLoading(false);
      }
    }
  }

  async function loadHealth() {
    try {
      const resp = await fetch("/healthz");
      const data = await resp.json();
      if (resp.ok && data.status === "ok") {
        healthPill.classList.remove("is-degraded");
        healthPill.textContent = `48 pages · ${data.tables_count} tables · ${data.figures_count} figures`;
      } else {
        healthPill.classList.add("is-degraded");
        healthPill.textContent = "Index degraded · check /healthz";
      }
      statTables.textContent = `${data.tables_count ?? 15} tables`;
      statFigures.textContent = `${data.figures_count ?? 18} figures`;
      statChunks.textContent = `${data.chunks_indexed ?? 0} chunks`;
    } catch (_err) {
      healthPill.classList.add("is-degraded");
      healthPill.textContent = "Server unreachable";
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion(questionInput.value);
  });

  questionInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      submitQuestion(questionInput.value);
    }
  });

  clearBtn.addEventListener("click", () => {
    requestSeq += 1;
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
    setLoading(false);
    questionInput.value = "";
    showEmptyState();
    questionInput.focus();
  });

  chipButtons.forEach((chip) => {
    chip.addEventListener("click", () => {
      if (inFlight) {
        return;
      }
      const q = chip.getAttribute("data-question") || "";
      questionInput.value = q;
      submitQuestion(q);
    });
  });

  loadHealth();
})();
