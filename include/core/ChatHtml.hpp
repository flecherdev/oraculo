#pragma once
#include <string>

namespace oraculo {

inline std::string chat_html() {
    return R"=CHAT=(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>oraculo &gt; chat</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap');

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    background: #0a0a0a;
    color: #00ff41;
    font-family: 'JetBrains Mono', 'Courier New', monospace;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  /* ── Matrix rain canvas (background) ── */
  #matrix-canvas {
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    z-index: 0;
    opacity: 0.06;
    pointer-events: none;
  }

  /* ── Header ── */
  .header {
    position: relative;
    z-index: 1;
    padding: 16px 24px;
    border-bottom: 1px solid #00ff41;
    display: flex;
    align-items: center;
    gap: 12px;
    background: #0a0a0a;
    flex-wrap: wrap;
  }
  .header h1 {
    font-size: 18px;
    font-weight: 700;
    color: #00ff41;
    letter-spacing: 2px;
  }
  .header .model-selector {
    font-size: 11px;
    display: flex;
    align-items: center;
    gap: 4px;
    opacity: 0.8;
  }
  .header .model-selector select {
    background: #111;
    border: 1px solid #1a3a1a;
    color: #00ff41;
    font-family: 'JetBrains Mono', 'Courier New', monospace;
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 3px;
    outline: none;
    cursor: pointer;
  }
  .header .model-selector select:focus {
    border-color: #00ff41;
  }
  .header .status {
    font-size: 11px;
    opacity: 0.7;
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .header .status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #555;
    display: inline-block;
  }
  .header .status-dot.online {
    background: #00ff41;
    box-shadow: 0 0 6px #00ff41;
  }

  /* ── Messages ── */
  .messages {
    position: relative;
    z-index: 1;
    flex: 1;
    overflow-y: auto;
    padding: 20px 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    scroll-behavior: smooth;
  }
  .messages::-webkit-scrollbar {
    width: 4px;
  }
  .messages::-webkit-scrollbar-thumb {
    background: #00ff41;
    border-radius: 2px;
  }
  .messages::-webkit-scrollbar-track {
    background: #111;
  }

  .msg {
    max-width: 85%;
    padding: 10px 14px;
    border-radius: 4px;
    line-height: 1.6;
    font-size: 13px;
    white-space: pre-wrap;
    word-wrap: break-word;
  }
  .msg.user {
    align-self: flex-end;
    background: #002200;
    border: 1px solid #00ff41;
    color: #adff9f;
  }
  .msg.assistant {
    align-self: flex-start;
    background: #111;
    border-left: 2px solid #00ff41;
    color: #00ff41;
  }
  .msg.system {
    align-self: center;
    background: #001100;
    border: 1px dashed #0a5;
    color: #0a5;
    font-size: 11px;
    opacity: 0.8;
  }

  .msg .label {
    font-size: 10px;
    opacity: 0.5;
    margin-bottom: 4px;
    letter-spacing: 1px;
  }
  .msg.user .label {
    text-align: right;
  }

  .msg .cursor {
    display: inline-block;
    width: 8px;
    height: 15px;
    background: #00ff41;
    animation: blink 0.8s step-end infinite;
    vertical-align: text-bottom;
    margin-left: 1px;
  }
  @keyframes blink {
    50% { opacity: 0; }
  }

  /* ── Thinking indicator ── */
  .thinking {
    align-self: flex-start;
    background: #111;
    border-left: 2px solid #00ff41;
    padding: 10px 14px;
    border-radius: 4px;
    font-size: 13px;
    color: #00ff41;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .thinking .dots span {
    display: inline-block;
    animation: dotPulse 1.4s infinite;
    font-size: 18px;
    line-height: 1;
  }
  .thinking .dots span:nth-child(2) { animation-delay: 0.2s; }
  .thinking .dots span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes dotPulse {
    0%, 80%, 100% { opacity: 0.2; }
    40% { opacity: 1; }
  }

  /* ── Input ── */
  .input-area {
    position: relative;
    z-index: 1;
    padding: 12px 24px;
    border-top: 1px solid #1a3a1a;
    background: #0a0a0a;
    display: flex;
    gap: 8px;
  }
  .input-area input {
    flex: 1;
    background: #0d0d0d;
    border: 1px solid #1a3a1a;
    border-radius: 4px;
    padding: 10px 14px;
    color: #00ff41;
    font-family: 'JetBrains Mono', 'Courier New', monospace;
    font-size: 13px;
    outline: none;
    transition: border 0.2s;
  }
  .input-area input:focus {
    border-color: #00ff41;
  }
  .input-area input::placeholder {
    color: #1a5a1a;
  }
  .input-area button {
    background: #002200;
    border: 1px solid #00ff41;
    border-radius: 4px;
    padding: 10px 18px;
    color: #00ff41;
    font-family: 'JetBrains Mono', 'Courier New', monospace;
    font-size: 13px;
    cursor: pointer;
    transition: background 0.2s;
  }
  .input-area button:hover {
    background: #003300;
  }
  .input-area button:disabled {
    opacity: 0.3;
    cursor: not-allowed;
  }

  /* ── Welcome ── */
  .welcome {
    align-self: center;
    text-align: center;
    padding: 40px 20px;
    opacity: 0.4;
  }
  .welcome .logo {
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 4px;
    margin-bottom: 8px;
  }
  .welcome .sub {
    font-size: 11px;
  }

  /* ── Responsive ── */
  @media (max-width: 600px) {
    .msg { max-width: 95%; font-size: 12px; }
    .messages { padding: 12px; }
    .input-area { padding: 8px 12px; }
  }
</style>
</head>
<body>

<canvas id="matrix-canvas"></canvas>

<div class="header">
  <h1>oraculo &gt; chat</h1>
  <div class="model-selector">
    model: <select id="model-select"></select>
  </div>
  <div class="status">
    <span class="status-dot" id="status-dot"></span>
    <span id="status-text">connecting...</span>
  </div>
</div>

<div class="messages" id="messages">
  <div class="welcome" id="welcome">
    <div class="logo">[_ oraculo _]</div>
    <div class="sub">type a message to start &nbsp; &gt;&gt;</div>
  </div>
</div>

<div class="input-area">
  <input type="text" id="input" placeholder="&gt; message..." autofocus>
  <button id="send-btn">send</button>
</div>

<script>
// ── Matrix Rain ──
(function() {
  const canvas = document.getElementById('matrix-canvas');
  const ctx = canvas.getContext('2d');

  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener('resize', resize);

  const cols = Math.floor(canvas.width / 14);
  const drops = Array(cols).fill(0);
  const chars = '01アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン';

  function draw() {
    ctx.fillStyle = 'rgba(10, 10, 10, 0.05)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#00ff41';
    ctx.font = '14px monospace';

    for (let i = 0; i < drops.length; i++) {
      if (drops[i] * 14 > canvas.height && Math.random() > 0.975) {
        drops[i] = 0;
      }
      const c = chars[Math.floor(Math.random() * chars.length)];
      ctx.fillText(c, i * 14, drops[i] * 14);
      drops[i]++;
    }
  }
  setInterval(draw, 50);
})();

// ── Chat ──
const messagesEl = document.getElementById('messages');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('send-btn');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const welcomeEl = document.getElementById('welcome');
const modelSelect = document.getElementById('model-select');

let currentAbortController = null;
let currentModel = 'default';

async function loadModels() {
  try {
    const resp = await fetch('/v1/models', { signal: AbortSignal.timeout(3000) });
    const data = await resp.json();
    modelSelect.innerHTML = '';
    const models = data.data || [];
    models.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = m.id + (m.architecture ? ' (' + m.architecture + ')' : '');
      modelSelect.appendChild(opt);
    });
    if (models.length > 0) {
      modelSelect.value = models[0].id;
      currentModel = models[0].id;
    }
  } catch {}
}

function setStatus(online) {
  statusDot.classList.toggle('online', online);
  statusText.textContent = online ? 'connected' : 'disconnected';
}

function addMessage(role, content, modelName) {
  welcomeEl.style.display = 'none';

  const div = document.createElement('div');
  div.className = `msg ${role}`;

  const label = document.createElement('div');
  label.className = 'label';
  if (role === 'user') {
    label.textContent = '>> you';
  } else if (role === 'assistant') {
    label.textContent = '<< ' + (modelName || 'oraculo');
  } else {
    label.textContent = '** ' + (modelName || 'system');
  }
  div.appendChild(label);

  const text = document.createElement('span');
  text.textContent = content;
  div.appendChild(text);

  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function addStreamingMessage(modelName) {
  welcomeEl.style.display = 'none';
  removeThinking();

  const div = document.createElement('div');
  div.className = 'msg assistant';

  const label = document.createElement('div');
  label.className = 'label';
  label.textContent = '<< ' + (modelName || 'oraculo');
  div.appendChild(label);

  const text = document.createElement('span');
  div.appendChild(text);

  const cursor = document.createElement('span');
  cursor.className = 'cursor';
  div.appendChild(cursor);

  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return { el: div, textEl: text, cursorEl: cursor, labelEl: label };
}

function showThinking() {
  welcomeEl.style.display = 'none';
  removeThinking();

  const div = document.createElement('div');
  div.className = 'thinking';
  div.id = 'thinking-indicator';

  const label = document.createElement('span');
  label.textContent = 'thinking';
  div.appendChild(label);

  const dots = document.createElement('span');
  dots.className = 'dots';
  dots.innerHTML = '<span>.</span><span>.</span><span>.</span>';
  div.appendChild(dots);

  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function removeThinking() {
  const el = document.getElementById('thinking-indicator');
  if (el) el.remove();
}

function setInputEnabled(enabled) {
  inputEl.disabled = !enabled;
  sendBtn.disabled = !enabled;
  if (enabled) inputEl.focus();
}

async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text) return;

  if (currentAbortController) {
    currentAbortController.abort();
    currentAbortController = null;
  }

  inputEl.value = '';
  currentModel = modelSelect.value || 'default';
  addMessage('user', text);
  showThinking();
  setInputEnabled(false);

  const body = JSON.stringify({
    model: currentModel,
    stream: true,
    messages: [{ role: 'user', content: text }]
  });

  currentAbortController = new AbortController();

  try {
    const response = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body,
      signal: currentAbortController.signal
    });

    if (!response.ok) {
      const errText = await response.text();
      removeThinking();
      addMessage('system', `Error ${response.status}: ${errText}`);
      setInputEnabled(true);
      currentAbortController = null;
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const stream = addStreamingMessage(currentModel);
    let buffer = '';
    let firstEvent = true;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = line.slice(6);
          if (data === '[DONE]') continue;
          try {
            const parsed = JSON.parse(data);
            // Update label with model name from first event
            if (firstEvent && parsed.model) {
              stream.labelEl.textContent = '<< ' + parsed.model;
              firstEvent = false;
            }
            const choices = parsed.choices;
            if (choices && choices.length > 0) {
              const delta = choices[0].delta;
              if (delta && delta.content && delta.content.trim()) {
                stream.textEl.textContent += delta.content;
                stream.cursorEl.remove();
                const newCursor = document.createElement('span');
                newCursor.className = 'cursor';
                stream.el.appendChild(newCursor);
                stream.cursorEl = newCursor;
                messagesEl.scrollTop = messagesEl.scrollHeight;
              }
              if (choices[0].finish_reason) {
                stream.cursorEl.remove();
              }
            }
          } catch (_) {}
        }
      }
    }

    // Process remaining buffer
    if (buffer.startsWith('data: ')) {
      const data = buffer.slice(6);
      if (data !== '[DONE]') {
        try {
          const parsed = JSON.parse(data);
          const choices = parsed.choices;
          if (choices && choices.length > 0) {
            const delta = choices[0].delta;
            if (delta && delta.content && delta.content.trim()) {
              stream.textEl.textContent += delta.content;
            }
            if (choices[0].finish_reason) {
              stream.cursorEl.remove();
            }
          }
        } catch (_) {}
      }
    }

    if (stream.cursorEl && stream.cursorEl.parentNode) {
      stream.cursorEl.remove();
    }

    removeThinking();
  } catch (err) {
    if (err.name === 'AbortError') return;
    removeThinking();
    addMessage('system', `Connection error: ${err.message}`);
  } finally {
    setInputEnabled(true);
    currentAbortController = null;
  }
}

// ── Event handlers ──
sendBtn.addEventListener('click', sendMessage);
inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// ── Connection check ──
async function checkConnection() {
  try {
    const resp = await fetch('/health', { signal: AbortSignal.timeout(2000) });
    setStatus(resp.ok);
    if (resp.ok) await loadModels();
  } catch {
    setStatus(false);
  }
}
checkConnection();
setInterval(checkConnection, 5000);
</script>
</body>
</html>
)=CHAT=";
}
} // namespace oraculo
