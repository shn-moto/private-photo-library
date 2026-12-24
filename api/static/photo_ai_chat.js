/**
 * photo_ai_chat.js — AI Q&A chat about the current photo in lightbox.
 *
 * Uses Gemini Vision API (server-side) to answer questions about the photo:
 *   - "Что на фото?" — describe the image
 *   - "Где это?" — identify the location
 *   - "Что тут написано?" — OCR text recognition
 *   - "Переведи текст на русский" — translate visible text
 *   - Free-form follow-up questions
 *
 * window.PhotoAIChat API:
 *   init({ getImageId })    — initialize (pass function returning current lightbox image_id)
 *   open()                  — open chat panel
 *   close()                 — close chat panel
 *   reset()                 — forget the conversation; pages call it when the lightbox closes
 *   onImageChanged()        — reset conversation when user navigates to another photo
 */
window.PhotoAIChat = (function () {
    'use strict';

    var _getImageId = null;
    var _panel = null;
    var _chatEl = null;
    var _inputEl = null;
    var _sendBtn = null;
    var _history = [];   // conversation_history for server
    var _imageId = null;  // current photo id
    var _loading = false;
    var _session = 0;     // grows on every reset, so a late answer cannot land in a new chat

    // ── CSS injection ────────────────────────────────────────────────────
    if (!document.getElementById('photo-ai-chat-styles')) {
        var s = document.createElement('style');
        s.id = 'photo-ai-chat-styles';
        s.textContent = '\
/* AI chat button in lightbox controls */\
.btn-icon.photo-ai-btn {\
    font-style: normal;\
    font-size: 16px;\
}\
\
/* Chat panel — slides in from right */\
.photo-ai-panel {\
    position: fixed;\
    top: 0; right: 0;\
    width: 380px;\
    max-width: 92vw;\
    height: 100vh;\
    background: #13152a;\
    border-left: 1px solid #333;\
    z-index: 1200;\
    display: flex;\
    flex-direction: column;\
    transform: translateX(100%);\
    transition: transform 0.25s ease;\
    box-shadow: -4px 0 24px rgba(0,0,0,0.5);\
}\
.photo-ai-panel.open {\
    transform: translateX(0);\
}\
\
/* Header */\
.photo-ai-header {\
    display: flex;\
    align-items: center;\
    justify-content: space-between;\
    padding: 12px 16px;\
    border-bottom: 1px solid #333;\
    background: #16213e;\
    flex-shrink: 0;\
}\
.photo-ai-header h3 {\
    margin: 0;\
    font-size: 15px;\
    color: #4ade80;\
    font-weight: 600;\
}\
.photo-ai-close {\
    width: 30px; height: 30px;\
    border-radius: 50%;\
    background: rgba(255,255,255,0.08);\
    border: none;\
    color: #aaa;\
    font-size: 18px;\
    cursor: pointer;\
    display: flex;\
    align-items: center;\
    justify-content: center;\
    transition: background 0.15s;\
}\
.photo-ai-close:hover { background: #e94560; color: #fff; }\
\
/* Chat messages area */\
.photo-ai-messages {\
    flex: 1;\
    overflow-y: auto;\
    padding: 12px 14px;\
    display: flex;\
    flex-direction: column;\
    gap: 10px;\
}\
\
/* Message bubble */\
.pai-msg {\
    display: flex;\
    gap: 8px;\
    max-width: 95%;\
}\
.pai-msg.user {\
    align-self: flex-end;\
    flex-direction: row-reverse;\
}\
.pai-msg.assistant {\
    align-self: flex-start;\
}\
.pai-avatar {\
    width: 28px; height: 28px;\
    border-radius: 50%;\
    display: flex;\
    align-items: center;\
    justify-content: center;\
    font-size: 14px;\
    flex-shrink: 0;\
}\
.pai-msg.user .pai-avatar {\
    background: rgba(59,130,246,0.2);\
}\
.pai-msg.assistant .pai-avatar {\
    background: rgba(74,222,128,0.2);\
}\
.pai-bubble {\
    padding: 8px 12px;\
    border-radius: 12px;\
    font-size: 13px;\
    line-height: 1.5;\
    word-break: break-word;\
    white-space: pre-wrap;\
}\
.pai-msg.user .pai-bubble {\
    background: rgba(59,130,246,0.15);\
    color: #93c5fd;\
    border-bottom-right-radius: 4px;\
}\
.pai-msg.assistant .pai-bubble {\
    background: rgba(74,222,128,0.1);\
    color: #d1d5db;\
    border-bottom-left-radius: 4px;\
}\
\
/* Document photo preview */\
.pai-preview {\
    margin: 8px 0 4px 34px;\
    background: rgba(255,255,255,0.04);\
    border: 1px solid rgba(255,255,255,0.1);\
    border-radius: 12px;\
    padding: 10px;\
}\
.pai-preview img {\
    display: block;\
    max-width: 190px;\
    width: 100%;\
    border-radius: 6px;\
    background: #fff;\
    margin: 0 auto 8px;\
}\
.pai-preview-meta {\
    font-size: 11px;\
    color: #9ca3af;\
    line-height: 1.5;\
    margin-bottom: 8px;\
}\
.pai-preview-warn {\
    color: #fbbf24;\
}\
.pai-preview-actions {\
    display: flex;\
    gap: 6px;\
}\
.pai-preview-actions button {\
    flex: 1;\
    padding: 7px 10px;\
    font-size: 12px;\
    border: none;\
    border-radius: 8px;\
    cursor: pointer;\
    background: rgba(255,255,255,0.08);\
    color: #d1d5db;\
}\
.pai-preview-actions button:hover:not(:disabled) {\
    background: rgba(255,255,255,0.14);\
}\
.pai-preview-actions button.primary {\
    background: rgba(74,222,128,0.18);\
    color: #86efac;\
}\
.pai-wait-note {\
    margin: 4px 0 0 34px;\
    font-size: 11px;\
    color: #9ca3af;\
}\
.pai-preview-actions button:disabled {\
    opacity: 0.5;\
    cursor: default;\
}\
\
/* Loading dots */\
.pai-dots {\
    display: flex;\
    gap: 4px;\
    padding: 8px 12px;\
}\
.pai-dots span {\
    width: 8px; height: 8px;\
    border-radius: 50%;\
    background: #4ade80;\
    animation: paiPulse 1.2s ease-in-out infinite;\
}\
.pai-dots span:nth-child(2) { animation-delay: 0.2s; }\
.pai-dots span:nth-child(3) { animation-delay: 0.4s; }\
@keyframes paiPulse {\
    0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); }\
    40% { opacity: 1; transform: scale(1.1); }\
}\
\
/* Quick chips */\
.pai-chips {\
    display: flex;\
    flex-wrap: wrap;\
    gap: 6px;\
    padding: 8px 14px;\
    border-bottom: 1px solid #222;\
    flex-shrink: 0;\
}\
.pai-chip {\
    padding: 5px 10px;\
    border-radius: 14px;\
    background: rgba(74,222,128,0.1);\
    border: 1px solid rgba(74,222,128,0.2);\
    color: #86efac;\
    font-size: 11px;\
    cursor: pointer;\
    transition: background 0.15s;\
    white-space: nowrap;\
}\
.pai-chip-doc {\
    background: rgba(74,222,128,0.12);\
    border-color: rgba(74,222,128,0.3);\
    color: #86efac;\
}\
.pai-chip:hover {\
    background: rgba(74,222,128,0.25);\
}\
\
/* Input area */\
.pai-input-area {\
    display: flex;\
    gap: 8px;\
    padding: 10px 14px;\
    border-top: 1px solid #333;\
    background: #16213e;\
    flex-shrink: 0;\
}\
.pai-input {\
    flex: 1;\
    background: #1a1a3e;\
    border: 1px solid #333;\
    border-radius: 8px;\
    padding: 8px 12px;\
    color: #e0e0e0;\
    font-size: 13px;\
    resize: none;\
    font-family: inherit;\
    outline: none;\
    min-height: 20px;\
    max-height: 80px;\
}\
.pai-input:focus { border-color: #4ade80; }\
.pai-input::placeholder { color: #555; }\
.pai-send {\
    padding: 0 14px;\
    border-radius: 8px;\
    background: #22c55e;\
    border: none;\
    color: #000;\
    font-weight: 600;\
    font-size: 13px;\
    cursor: pointer;\
    transition: background 0.15s;\
    white-space: nowrap;\
}\
.pai-send:hover { background: #16a34a; }\
.pai-send:disabled { background: #333; color: #666; cursor: default; }\
\
/* Mobile */\
@media (max-width: 500px) {\
    .photo-ai-panel { width: 100vw; max-width: 100vw; }\
}\
';
        document.head.appendChild(s);
    }

    // ── Build panel DOM ──────────────────────────────────────────────────

    function _createPanel() {
        if (_panel) return;

        var div = document.createElement('div');
        div.className = 'photo-ai-panel';
        div.id = 'photoAIPanel';
        div.innerHTML =
            '<div class="photo-ai-header">' +
                '<h3>✨ AI Ассистент</h3>' +
                '<button class="photo-ai-close" title="Закрыть">&times;</button>' +
            '</div>' +
            '<div class="pai-chips">' +
                '<span class="pai-chip" data-q="Что на фото?">🔍 Что на фото?</span>' +
                '<span class="pai-chip" data-q="Где это?">📍 Где это?</span>' +
                '<span class="pai-chip" data-q="Что тут написано?">📝 Что тут написано?</span>' +
                '<span class="pai-chip" data-q="Переведи текст">🌐 Переведи текст</span>' +
                '<span class="pai-chip pai-chip-doc" data-q="Подготовь фото на документы MOS на карту побыту">📄 Фото на документы</span>' +
            '</div>' +
            '<div class="photo-ai-messages" id="paiMessages"></div>' +
            '<div class="pai-input-area">' +
                '<textarea class="pai-input" id="paiInput" placeholder="Спросите о фото..." rows="1"></textarea>' +
                '<button class="pai-send" id="paiSend">➤</button>' +
            '</div>';

        document.body.appendChild(div);
        _panel = div;

        _chatEl = div.querySelector('#paiMessages');
        _inputEl = div.querySelector('#paiInput');
        _sendBtn = div.querySelector('#paiSend');

        // Close button
        div.querySelector('.photo-ai-close').onclick = close;

        // Send button
        _sendBtn.onclick = function () { _send(); };

        // Enter to send (Shift+Enter for newline)
        _inputEl.addEventListener('keydown', function (e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                _send();
            }
        });

        // Auto-resize textarea
        _inputEl.addEventListener('input', function () {
            this.style.height = 'auto';
            this.style.height = Math.min(this.scrollHeight, 80) + 'px';
        });

        // Chips
        div.querySelectorAll('.pai-chip').forEach(function (chip) {
            chip.onclick = function () {
                if (_loading) return;
                var q = chip.getAttribute('data-q');
                // The button means "from scratch": with the old history the assistant
                // carries the previous draft's settings over to the new photo.
                if (chip.classList.contains('pai-chip-doc')) _forget();
                _inputEl.value = q;
                _send();
            };
        });

        // Escape when focused in input — close panel
        _inputEl.addEventListener('keydown', function (e) {
            if (e.key === 'Escape') {
                close();
                return;
            }
        });
    }

    // ── Message rendering ────────────────────────────────────────────────

    function _addMsg(role, text) {
        var msg = document.createElement('div');
        msg.className = 'pai-msg ' + role;

        var avatar = document.createElement('div');
        avatar.className = 'pai-avatar';
        avatar.textContent = role === 'user' ? '👤' : '🤖';

        var bubble = document.createElement('div');
        bubble.className = 'pai-bubble';
        bubble.textContent = text;

        msg.appendChild(avatar);
        msg.appendChild(bubble);
        _chatEl.appendChild(msg);
        _chatEl.scrollTop = _chatEl.scrollHeight;
    }

    // Preview of a prepared document photo. The image lives server-side under
    // a short-lived token — it is deliberately never pushed into the history the
    // model sees, so an edit turn costs a few hundred tokens, not a re-sent JPEG.
    function _addPreview(draft) {
        var box = document.createElement('div');
        box.className = 'pai-preview';

        var img = document.createElement('img');
        img.src = draft.url;
        img.alt = 'Фото на документы';
        box.appendChild(img);

        var r = draft.report || {};
        var meta = document.createElement('div');
        meta.className = 'pai-preview-meta';
        var lines = [];
        if (r.output) lines.push(r.output + ', ' + Math.round((r.bytes || 0) / 1024) + ' KB');
        if (r.head_ratio != null) {
            lines.push('голова ' + Math.round(r.head_ratio * 100) + '%' +
                (r.head_mm != null ? ' (' + r.head_mm + ' мм)' : '') +
                (r.head_in_spec ? ' \u2713' : ''));
        }
        meta.textContent = lines.join(' \u00B7 ');
        (draft.warnings || []).forEach(function (w) {
            var d = document.createElement('div');
            d.className = 'pai-preview-warn';
            d.textContent = '\u26A0 ' + w;
            meta.appendChild(d);
        });
        box.appendChild(meta);

        var actions = document.createElement('div');
        actions.className = 'pai-preview-actions';

        var dl = document.createElement('button');
        dl.textContent = '\u2B07 Скачать';
        dl.onclick = function () { window.location.href = '/documents/download/' + draft.token; };
        actions.appendChild(dl);

        var save = document.createElement('button');
        save.className = 'primary';
        save.textContent = '\u{1F4BE} Сохранить в архив';
        save.onclick = async function () {
            save.disabled = true;
            save.textContent = 'Сохраняю\u2026';
            try {
                var resp = await fetch('/documents/save', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ token: draft.token })
                });
                var data = {};
                try { data = await resp.json(); } catch (_) {}
                if (!resp.ok) {
                    save.disabled = false;
                    save.textContent = '\u{1F4BE} Сохранить в архив';
                    _addMsg('assistant', '\u274C ' + (data.detail || ('Ошибка: ' + resp.status)));
                    return;
                }
                save.textContent = '\u2713 Сохранено';
                var note = 'Сохранено в архив, ID ' + data.image_id;
                var idx = data.indexed || {};
                if (idx.faces) note += ', лиц в индексе: ' + idx.faces;
                _addMsg('assistant', note);
            } catch (err) {
                save.disabled = false;
                save.textContent = '\u{1F4BE} Сохранить в архив';
                _addMsg('assistant', '\u274C Ошибка связи: ' + err.message);
            }
        };
        actions.appendChild(save);

        box.appendChild(actions);
        _chatEl.appendChild(box);
        _chatEl.scrollTop = _chatEl.scrollHeight;
    }

    function _showDots(label) {
        if (label) {
            var note = document.createElement('div');
            note.className = 'pai-wait-note';
            note.textContent = label;
            _chatEl.appendChild(note);
        }
        var dots = document.createElement('div');
        dots.className = 'pai-msg assistant';
        dots.id = 'paiDotsMsg';

        var avatar = document.createElement('div');
        avatar.className = 'pai-avatar';
        avatar.textContent = '🤖';

        var dotsWrap = document.createElement('div');
        dotsWrap.className = 'pai-dots';
        dotsWrap.innerHTML = '<span></span><span></span><span></span>';

        dots.appendChild(avatar);
        dots.appendChild(dotsWrap);
        _chatEl.appendChild(dots);
        _chatEl.scrollTop = _chatEl.scrollHeight;
    }

    function _hideDots() {
        var note = _chatEl.querySelector('.pai-wait-note');
        if (note) note.remove();
        var d = document.getElementById('paiDotsMsg');
        if (d) d.remove();
    }

    // Start over: the next message goes without history.
    function _forget() {
        _session++;
        _history = [];
        if (_chatEl) _chatEl.innerHTML = '';
        _loading = false;
        if (_sendBtn) _sendBtn.disabled = false;
    }

    // ── Send message ─────────────────────────────────────────────────────

    async function _send() {
        if (_loading) return;
        var text = (_inputEl.value || '').trim();
        if (!text) return;

        var imageId = _getImageId ? _getImageId() : null;
        if (!imageId) return;

        // Reset history if image changed
        if (imageId !== _imageId) {
            _imageId = imageId;
            _forget();
        }
        var session = _session;

        _inputEl.value = '';
        _inputEl.style.height = 'auto';
        _addMsg('user', text);

        _loading = true;
        _sendBtn.disabled = true;
        // A document render loads the original, segments it and makes two model
        // calls — long enough that bare dots read as a hang.
        var isDoc = /документ|MOS|побыт|паспорт|визу|фон/i.test(text);
        _showDots(isDoc ? 'Обрабатываю фото — это занимает до минуты\u2026' : null);

        try {
            var resp = await fetch('/ai/photo-chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    image_id: imageId,
                    message: text,
                    conversation_history: _history
                })
            });

            if (session !== _session) return;  // the chat was started over meanwhile
            _hideDots();

            if (!resp.ok) {
                var errData = {};
                try { errData = await resp.json(); } catch (_) {}
                if (session !== _session) return;
                var errMsg = errData.detail || ('Ошибка: ' + resp.status);
                _addMsg('assistant', '\u274C ' + errMsg);
                return;
            }

            var data = await resp.json();
            if (session !== _session) return;
            _addMsg('assistant', data.message || '(пустой ответ)');
            if (data.preview) _addPreview(data.preview);
            // The words "скачай"/"сохрани" go through a tool; a download can only
            // be started here, in the browser.
            if (data.action && data.action.type === 'download' && data.action.url) {
                window.location.href = data.action.url;
            }
            _history = data.conversation_history || _history;

        } catch (err) {
            if (session !== _session) return;
            _hideDots();
            _addMsg('assistant', '\u274C Ошибка связи: ' + err.message);
        } finally {
            if (session === _session) {
                _loading = false;
                _sendBtn.disabled = false;
                _inputEl.focus();
            }
        }
    }

    // ── Public API ───────────────────────────────────────────────────────

    function init(opts) {
        _getImageId = opts.getImageId;
        _createPanel();
    }

    function open() {
        if (!_panel) _createPanel();

        var imageId = _getImageId ? _getImageId() : null;
        // If image changed, reset chat
        if (imageId && imageId !== _imageId) {
            _imageId = imageId;
            _forget();
        }

        _panel.classList.add('open');
        setTimeout(function () { _inputEl.focus(); }, 300);
    }

    function close() {
        if (_panel) _panel.classList.remove('open');
    }

    function reset() {
        close();
        _imageId = null;
        _forget();
    }

    function onImageChanged() {
        // Will be detected on next send — just close panel if open
        // This avoids clearing chat when user accidentally swipes
    }

    return {
        init: init,
        open: open,
        close: close,
        reset: reset,
        onImageChanged: onImageChanged
    };
})();
