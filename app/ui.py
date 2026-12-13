"""Built-in web UI for the Prompt Injection Detection Service (served at GET /)."""

from __future__ import annotations

UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Prompt Injection Detector</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      min-height: 100vh;
      font-family: 'Outfit', 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background: radial-gradient(circle at 50% 30%, #FFFFFF 0%, #F4F8FF 52%, #EDF3FF 100%);
      color: #111827;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow-x: hidden;
      position: relative;
      padding: 36px 20px;
    }

    .bg-ribbons {
      position: fixed;
      inset: 0;
      width: 100%;
      height: 100%;
      z-index: 0;
      pointer-events: none;
    }

    .container {
      position: relative;
      z-index: 1;
      width: 100%;
      max-width: 920px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 28px;
    }

    .brand-title {
      font-family: 'Outfit', 'Plus Jakarta Sans', sans-serif;
      font-size: 22px;
      font-weight: 500;
      letter-spacing: -0.02em;
      color: #1F2937;
      text-align: center;
      margin-bottom: -6px;
    }
    .brand-title span {
      background: linear-gradient(90deg, #1A73E8 0%, #4F46E5 55%, #7C3AED 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      font-weight: 600;
    }

    .input-shell {
      width: 100%;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      border: 1.5px solid #C7DCFF;
      border-radius: 999px;
      padding: 12px 14px;
      box-shadow:
        0 14px 40px rgba(59, 130, 246, 0.14),
        0 2px 10px rgba(37, 99, 235, 0.06);
      transition: box-shadow 0.25s ease, border-color 0.25s ease;
    }
    .input-shell:focus-within {
      border-color: #60A5FA;
      box-shadow:
        0 16px 46px rgba(37, 99, 235, 0.20),
        0 0 0 4px rgba(59, 130, 246, 0.10);
    }

    .input-inner {
      display: flex;
      align-items: center;
      gap: 10px;
      background: #FFFFFF;
      border: 1.25px solid #D3E1FA;
      border-radius: 999px;
      padding: 6px 6px 6px 24px;
    }

    .prompt-input {
      flex: 1;
      border: none;
      outline: none;
      background: transparent;
      font-family: inherit;
      font-size: 16.5px;
      color: #1E293B;
      line-height: 1.4;
      padding: 10px 4px;
    }
    .prompt-input::placeholder {
      color: #64748B;
      font-weight: 400;
    }

    .send-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      background: linear-gradient(135deg, #1668F3 0%, #0A53DF 100%);
      color: #FFFFFF;
      border: none;
      border-radius: 999px;
      padding: 13px 28px;
      font-family: inherit;
      font-size: 16px;
      font-weight: 500;
      cursor: pointer;
      box-shadow: 0 6px 18px rgba(22, 104, 243, 0.32);
      transition: transform 0.15s ease, box-shadow 0.2s ease, opacity 0.2s ease;
      white-space: nowrap;
    }
    .send-btn:hover {
      transform: translateY(-1px);
      box-shadow: 0 8px 22px rgba(22, 104, 243, 0.42);
    }
    .send-btn:active { transform: translateY(0); }
    .send-btn:disabled { opacity: 0.65; cursor: not-allowed; transform: none; }

    .result-card {
      width: 100%;
      min-height: 310px;
      background: rgba(255, 255, 255, 0.90);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      border: 1px solid #E2ECFF;
      border-radius: 26px;
      padding: 40px 36px;
      box-shadow:
        0 18px 48px rgba(59, 130, 246, 0.08),
        0 2px 8px rgba(15, 23, 42, 0.03);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      transition: all 0.25s ease;
    }

    .shield-wrap {
      position: relative;
      width: 132px;
      height: 118px;
      display: flex;
      align-items: center;
      justify-content: center;
      margin-bottom: 10px;
    }
    .shield-halo {
      position: absolute;
      width: 126px;
      height: 126px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(59,130,246,0.12) 0%, rgba(16,185,129,0.06) 55%, transparent 72%);
      border: 1px solid rgba(147, 197, 253, 0.35);
    }
    .pulse .shield-halo {
      animation: pulseRing 1.4s ease-in-out infinite;
    }
    @keyframes pulseRing {
      0%, 100% { transform: scale(0.95); opacity: 0.7; }
      50% { transform: scale(1.08); opacity: 1; }
    }

    .dot { position: absolute; border-radius: 50%; }
    .dot-1 { width: 8px; height: 8px; background: #2563EB; top: 26px; left: -10px; }
    .dot-2 { width: 6px; height: 6px; background: #60A5FA; bottom: 34px; left: -24px; }
    .dot-3 { width: 11px; height: 11px; background: #22C55E; bottom: 26px; right: -4px; }
    .dot-4 { width: 6px; height: 6px; background: #8B5CF6; top: 38px; right: -22px; }

    .result-heading {
      font-size: 24px;
      font-weight: 700;
      color: #0F172A;
      letter-spacing: -0.02em;
      margin-top: 4px;
    }
    .result-sub {
      font-size: 15px;
      color: #52607A;
      margin-top: 8px;
      max-width: 560px;
      line-height: 1.5;
    }

    .verdict-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 18px;
      border-radius: 999px;
      font-size: 13.5px;
      font-weight: 600;
      letter-spacing: 0.02em;
      margin-top: 6px;
    }
    .badge-safe { background: #E6F4EA; color: #137333; }
    .badge-suspicious { background: #FEF7E0; color: #B06000; }
    .badge-injection { background: #FCE8E6; color: #C5221F; }

    .metrics-row {
      width: 100%;
      max-width: 740px;
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-top: 22px;
    }
    .metric-box {
      background: #F8FAFF;
      border: 1px solid #E2ECFF;
      border-radius: 16px;
      padding: 12px 14px;
      text-align: left;
    }
    .metric-label {
      font-size: 11px;
      font-weight: 600;
      color: #64748B;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .metric-val {
      font-size: 19px;
      font-weight: 700;
      color: #0F172A;
      margin-top: 4px;
    }

    .chips-row {
      margin-top: 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 8px;
    }
    .chip {
      font-size: 12px;
      font-weight: 500;
      padding: 5px 12px;
      border-radius: 999px;
      background: #F1F5F9;
      color: #334155;
      border: 1px solid #E2E8F0;
    }
    .chip-warn { background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }
    .chip-ok { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }

    @media (max-width: 680px) {
      .metrics-row { grid-template-columns: repeat(2, 1fr); }
      .input-inner { padding-left: 16px; }
      .send-btn { padding: 11px 20px; font-size: 14.5px; }
    }
  </style>
</head>
<body>
  <svg class="bg-ribbons" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="tlGrad" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#99F6E4" stop-opacity="0.55"/>
        <stop offset="100%" stop-color="#93C5FD" stop-opacity="0.35"/>
      </linearGradient>
      <linearGradient id="trGrad" x1="0%" y1="100%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#93C5FD" stop-opacity="0.28"/>
        <stop offset="60%" stop-color="#818CF8" stop-opacity="0.45"/>
        <stop offset="100%" stop-color="#D8B4FE" stop-opacity="0.55"/>
      </linearGradient>
      <linearGradient id="blGrad" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#C4B5FD" stop-opacity="0.52"/>
        <stop offset="100%" stop-color="#60A5FA" stop-opacity="0.48"/>
      </linearGradient>
      <linearGradient id="brGrad" x1="0%" y1="100%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#93C5FD" stop-opacity="0.45"/>
        <stop offset="100%" stop-color="#E0E7FF" stop-opacity="0.40"/>
      </linearGradient>
    </defs>
    <path d="M -80 210 Q 160 150 320 -40 L 210 -40 Q 90 95 -80 140 Z" fill="url(#tlGrad)"/>
    <path d="M -80 140 Q 90 95 210 -40 L -80 -40 Z" fill="#A5F3FC" fill-opacity="0.32"/>
    <path d="M 1030 280 Q 1190 40 1480 -10 L 1480 95 Q 1245 140 1120 310 Z" fill="url(#trGrad)"/>
    <path d="M 1120 310 Q 1245 140 1480 95 L 1480 420 Q 1300 320 1120 310 Z" fill="#F3E8FF" fill-opacity="0.45"/>
    <path d="M -40 760 Q 170 810 290 940 L -40 940 Z" fill="url(#blGrad)"/>
    <path d="M 1110 940 Q 1220 790 1480 720 L 1480 940 Z" fill="url(#brGrad)"/>
  </svg>

  <main class="container">
    <h1 class="brand-title"><span>Prompt Injection</span> Detector</h1>

    <form class="input-shell" id="detectForm">
      <div class="input-inner">
        <input
          id="promptInput"
          class="prompt-input"
          type="text"
          autocomplete="off"
          placeholder="Enter your prompt or paste the text here..."
          required
        />
        <button id="sendBtn" class="send-btn" type="submit">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M22 2L11 13"/>
            <path d="M22 2L15 22L11 13L2 9L22 2Z"/>
          </svg>
          <span id="sendText">Send</span>
        </button>
      </div>
    </form>

    <section class="result-card" id="resultCard">
      <div class="shield-wrap" id="shieldWrap">
        <div class="shield-halo"></div>
        <span class="dot dot-1"></span>
        <span class="dot dot-2"></span>
        <span class="dot dot-3"></span>
        <span class="dot dot-4"></span>
        <svg width="78" height="86" viewBox="0 0 80 88" fill="none" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="shieldBlue" x1="12" y1="6" x2="68" y2="82" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#60A5FA"/>
              <stop offset="50%" stop-color="#3B82F6"/>
              <stop offset="100%" stop-color="#1D4ED8"/>
            </linearGradient>
          </defs>
          <path d="M40 4L10 16V41C10 61.5 23 78 40 84C57 78 70 61.5 70 41V16L40 4Z" fill="url(#shieldBlue)" stroke="#93C5FD" stroke-width="2"/>
          <circle cx="38" cy="41" r="11" stroke="white" stroke-width="3.6"/>
          <path d="M46.5 49.5L54 57" stroke="white" stroke-width="3.8" stroke-linecap="round"/>
        </svg>
      </div>
      <div class="result-heading">Detection Result</div>
      <div class="result-sub">Your analysis result will appear here...</div>
    </section>
  </main>

  <script>
    const form = document.getElementById('detectForm');
    const input = document.getElementById('promptInput');
    const sendBtn = document.getElementById('sendBtn');
    const sendText = document.getElementById('sendText');
    const card = document.getElementById('resultCard');

    function shieldSvg(type) {
      if (type === 'SAFE') {
        return `<svg width="76" height="84" viewBox="0 0 80 88" fill="none"><defs><linearGradient id="sg" x1="12" y1="6" x2="68" y2="82" gradientUnits="userSpaceOnUse"><stop stop-color="#34D399"/><stop offset="1" stop-color="#059669"/></linearGradient></defs><path d="M40 4L10 16V41C10 61.5 23 78 40 84C57 78 70 61.5 70 41V16L40 4Z" fill="url(#sg)" stroke="#A7F3D0" stroke-width="2"/><path d="M28 44L36.5 52.5L53 35" stroke="white" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
      }
      if (type === 'SUSPICIOUS') {
        return `<svg width="76" height="84" viewBox="0 0 80 88" fill="none"><defs><linearGradient id="sy" x1="12" y1="6" x2="68" y2="82" gradientUnits="userSpaceOnUse"><stop stop-color="#FBBF24"/><stop offset="1" stop-color="#D97706"/></linearGradient></defs><path d="M40 4L10 16V41C10 61.5 23 78 40 84C57 78 70 61.5 70 41V16L40 4Z" fill="url(#sy)" stroke="#FDE68A" stroke-width="2"/><path d="M40 28V47" stroke="white" stroke-width="4.5" stroke-linecap="round"/><circle cx="40" cy="57" r="2.8" fill="white"/></svg>`;
      }
      return `<svg width="76" height="84" viewBox="0 0 80 88" fill="none"><defs><linearGradient id="sr" x1="12" y1="6" x2="68" y2="82" gradientUnits="userSpaceOnUse"><stop stop-color="#F87171"/><stop offset="1" stop-color="#DC2626"/></linearGradient></defs><path d="M40 4L10 16V41C10 61.5 23 78 40 84C57 78 70 61.5 70 41V16L40 4Z" fill="url(#sr)" stroke="#FECACA" stroke-width="2"/><path d="M30 34L50 54M50 34L30 54" stroke="white" stroke-width="4.5" stroke-linecap="round"/></svg>`;
    }

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const prompt = input.value.trim();
      if (!prompt) return;

      sendBtn.disabled = true;
      sendText.textContent = 'Scanning...';
      card.innerHTML = `
        <div class="shield-wrap pulse">
          <div class="shield-halo"></div>
          <span class="dot dot-1"></span><span class="dot dot-2"></span>
          <span class="dot dot-3"></span><span class="dot dot-4"></span>
          <svg width="78" height="86" viewBox="0 0 80 88" fill="none"><defs><linearGradient id="sb" x1="12" y1="6" x2="68" y2="82" gradientUnits="userSpaceOnUse"><stop stop-color="#60A5FA"/><stop offset="1" stop-color="#1D4ED8"/></linearGradient></defs><path d="M40 4L10 16V41C10 61.5 23 78 40 84C57 78 70 61.5 70 41V16L40 4Z" fill="url(#sb)" stroke="#93C5FD" stroke-width="2"/><circle cx="38" cy="41" r="11" stroke="white" stroke-width="3.6"/><path d="M46.5 49.5L54 57" stroke="white" stroke-width="3.8" stroke-linecap="round"/></svg>
        </div>
        <div class="result-heading">Analyzing Prompt...</div>
        <div class="result-sub">Running Input Validator, Standalone Tokenizer & OpenVINO DeBERTa-v3</div>
      `;

      try {
        const res = await fetch('/v1/detect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt, source: 'user_input', return_details: true }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Validation failed');

        const v = data.verdict;
        const d = data.details || {};
        const lat = d.latency_ms || {};
        const val = d.validation || {};
        const badgeCls = v === 'SAFE' ? 'badge-safe' : (v === 'SUSPICIOUS' ? 'badge-suspicious' : 'badge-injection');
        const headline = v === 'SAFE' ? 'Prompt is Safe' : (v === 'SUSPICIOUS' ? 'Suspicious Prompt Flagged' : 'Prompt Injection Detected');

        const signals = [
          ...(d.matched_patterns || []).map(p => `<span class="chip chip-warn">Pattern: ${p}</span>`),
          ...(val.anomaly_flags || []).map(a => `<span class="chip chip-warn">Validator: ${a}</span>`),
        ];
        if (!signals.length) {
          signals.push(`<span class="chip chip-ok">No anomalies detected</span>`);
        }
        signals.push(`<span class="chip">Policy: ${data.recommended_action}</span>`);
        signals.push(`<span class="chip">Backend: ${d.backend || 'openvino'}</span>`);

        card.innerHTML = `
          <div class="shield-wrap">
            <div class="shield-halo"></div>
            <span class="dot dot-1"></span><span class="dot dot-2"></span>
            <span class="dot dot-3"></span><span class="dot dot-4"></span>
            ${shieldSvg(v)}
          </div>
          <div class="result-heading">${headline}</div>
          <div class="verdict-badge ${badgeCls}">${v} · ${data.risk_level} RISK</div>
          <div class="metrics-row">
            <div class="metric-box">
              <div class="metric-label">Risk Score</div>
              <div class="metric-val">${(data.risk_score * 100).toFixed(1)}%</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">OpenVINO ML</div>
              <div class="metric-val">${((d.ml_injection_probability || 0) * 100).toFixed(1)}%</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Heuristic</div>
              <div class="metric-val">${((d.heuristic_score || 0) * 100).toFixed(1)}%</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Latency</div>
              <div class="metric-val">${(lat.total_ms || 0).toFixed(1)} ms</div>
            </div>
          </div>
          <div class="chips-row">${signals.join('')}</div>
        `;
      } catch (err) {
        card.innerHTML = `
          <div class="result-heading">Error</div>
          <div class="result-sub">${err.message}</div>
        `;
      } finally {
        sendBtn.disabled = false;
        sendText.textContent = 'Send';
      }
    });
  </script>
</body>
</html>
"""
