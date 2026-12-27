/** WebSocket client with 500ms ping/pong RTT, exponential backoff, no offline cmd queue. */

const EXPECTED_SCHEMA_VERSION = 1;

export class WSClient {
  constructor({ onState, onEvent, onAck, onStatus, onReconnect, onVersionMismatch, onServerShutdown }) {
    this._onState = onState;
    this._onEvent = onEvent;
    this._onAck = onAck;
    this._onStatus = onStatus;
    this._onReconnect = onReconnect;
    this._onVersionMismatch = onVersionMismatch;
    this._onServerShutdown = onServerShutdown;

    this._ws = null;
    this._closed = false;
    this._hasConnectedOnce = false;
    this._lastPongAt = 0;
    this._retryMs = 250;
    this._cmdSeq = Date.now() * 100;
    this._pingSeq = 1;
    this._pingSentAt = new Map();
    this._pingTimer = null;
    this._reconnectTimer = null;
    this._pendingAcks = new Map();
  }

  connect() {
    this._closed = false;
    this._openSocket();
  }

  close() {
    this._closed = true;
    clearInterval(this._pingTimer);
    clearTimeout(this._reconnectTimer);
    if (this._ws) {
      try { this._ws.close(); } catch (_e) {}
    }
  }

  _openSocket() {
    if (this._closed) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws`;
    const ws = new WebSocket(url);
    this._ws = ws;

    ws.onopen = () => {
      const wasReconnect = this._hasConnectedOnce;
      this._hasConnectedOnce = true;
      this._retryMs = 250;
      this._lastPongAt = performance.now();
      this._onStatus("connected", 0);
      if (wasReconnect && this._onReconnect) this._onReconnect();
      clearInterval(this._pingTimer);
      this._pingTimer = setInterval(() => this._sendPing(), 500);
      this._sendPing();
    };

    ws.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_e) {
        return;
      }
      if (msg.schema_version && msg.schema_version !== EXPECTED_SCHEMA_VERSION) {
        this._onVersionMismatch(msg.schema_version);
        return;
      }
      if (msg.type === "server_shutdown" || msg.t === "server_shutdown") {
        this._closed = true;
        clearInterval(this._pingTimer);
        clearTimeout(this._reconnectTimer);
        if (this._onServerShutdown) this._onServerShutdown();
        try { ws.close(); } catch (_e) {}
        return;
      }
      if (msg.t === "pong") {
        this._lastPongAt = performance.now();
        const sent = this._pingSentAt.get(msg.n);
        if (sent !== undefined) {
          this._pingSentAt.delete(msg.n);
          this._onStatus("connected", Math.max(0, performance.now() - sent));
        }
        return;
      }
      if (msg.t === "state") {
        this._onState(msg.d);
      } else if (msg.t === "event") {
        this._onEvent(msg.kind, msg.d);
      } else if (msg.t === "ack") {
        const cb = this._pendingAcks.get(msg.id);
        if (cb) {
          this._pendingAcks.delete(msg.id);
          cb(msg);
        }
        this._onAck(msg);
      }
    };

    ws.onclose = () => {
      clearInterval(this._pingTimer);
      this._pingSentAt.clear();
      for (const cb of this._pendingAcks.values()) {
        cb({ ok: false, reason: "disconnected", d: {} });
      }
      this._pendingAcks.clear();
      if (this._closed) return;
      this._onStatus("reconnecting", 0);
      this._reconnectTimer = setTimeout(() => {
        this._retryMs = Math.min(4000, this._retryMs * 2);
        this._openSocket();
      }, this._retryMs);
    };

    ws.onerror = () => {
      this._onStatus("disconnected", 0);
    };
  }

  _sendPing() {
    if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return;
    if (this._lastPongAt > 0 && (performance.now() - this._lastPongAt) > 2500) {
      this._onStatus("disconnected", 0);
      try { this._ws.close(); } catch (_e) {}
      return;
    }
    const n = this._pingSeq++;
    this._pingSentAt.set(n, performance.now());
    if (this._pingSentAt.size > 32) {
      const oldest = this._pingSentAt.keys().next().value;
      this._pingSentAt.delete(oldest);
    }
    this._ws.send(JSON.stringify({ t: "ping", n }));
  }

  /** Send command ONLY when WS is OPEN (never queues commands offline). */
  sendCommand(name, args = {}, onAck = null) {
    if (!this._ws || this._ws.readyState !== WebSocket.OPEN) {
      if (onAck) onAck({ ok: false, reason: "disconnected", d: {} });
      return false;
    }
    const id = this._cmdSeq++;
    if (onAck) this._pendingAcks.set(id, onAck);
    this._ws.send(JSON.stringify({ t: "cmd", id, name, args }));
    return true;
  }
}
