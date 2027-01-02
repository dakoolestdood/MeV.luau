"use client";

import { useEffect, useRef, useState } from "react";

type Message = { role: "user" | "assistant"; content: string };
const starter: Message[] = [{
  role: "assistant",
  content: "I'm MeV. My own language model is being built from the ground up. Once a trained checkpoint is connected, this is where our conversations will happen.",
}];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>(starter);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [modelStatus, setModelStatus] = useState("CHECKING MODEL");
  const bottom = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLTextAreaElement>(null);

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);
  useEffect(() => {
    let active = true;
    fetch("/api/health", { cache: "no-store" }).then((r) => r.json()).then((data) => {
      if (!active) return;
      const labels: Record<string, string> = { ready: "MODEL ONLINE", checkpoint_missing: "CHECKPOINT MISSING", not_configured: "MODEL NOT CONNECTED", unreachable: "MODEL OFFLINE", unavailable: "MODEL OFFLINE" };
      setModelStatus(labels[data.status] || "MODEL STATUS UNKNOWN");
    }).catch(() => { if (active) setModelStatus("MODEL STATUS UNKNOWN"); });
    return () => { active = false; };
  }, []);

  async function send() {
    const content = input.trim();
    if (!content || busy) return;
    const next = [...messages, { role: "user" as const, content }];
    setMessages(next);
    setInput("");
    setNotice("");
    setBusy(true);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ messages: next.filter((m) => m !== starter[0]) }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "MeV could not respond.");
      if (typeof data.reply !== "string") throw new Error("The model service returned no reply.");
      setMessages((current) => [...current, { role: "assistant", content: data.reply }]);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Something went wrong.";
      setNotice(message);
    } finally {
      setBusy(false);
      field.current?.focus();
    }
  }

  function reset() {
    setMessages(starter);
    setNotice("");
    setInput("");
  }

  return (
    <main className="shell">
      <aside className="rail">
        <a className="brand" href="/" aria-label="MeV home"><span className="brand-mark">M</span><span>MeV<span className="brand-dot">.</span></span></a>
        <button className="new-chat" onClick={reset}><span>＋</span> New chat</button>
        <div className="rail-label">WORKSPACE</div>
        <div className="rail-item active"><span className="rail-icon">◈</span> Chat</div>
        <div className="rail-item muted"><span className="rail-icon">⌘</span> Model lab <span className="soon">BUILDING</span></div>
        <div className="rail-spacer" />
        <div className="project-card"><span className="pulse" /> <div><b>Independent model</b><small>Training from zero</small></div></div>
        <div className="rail-footer">MEV RESEARCH PREVIEW <span>V0.1</span></div>
      </aside>

      <section className="main-panel">
        <header className="topbar"><div className="mobile-brand"><span className="brand-mark">M</span> MeV</div><div className="model-status"><span className="status-dot" /> MEV <span className="status-divider">/</span> {modelStatus}</div><button className="reset-button" onClick={reset}>↺ <span>Reset chat</span></button></header>

        <div className="conversation">
          <div className="intro">
            <div className="eyebrow"><span className="eyebrow-line" /> THE INDEPENDENT MODEL PROJECT</div>
            <h1>Intelligence,<br /><em>built from zero.</em></h1>
            <p>Not an API wrapper. Not a repackaged model.<br className="desktop-break" /> A language model we train, understand, and improve ourselves.</p>
            <div className="intro-rule"><span /> <small>MEV · FOUNDATION PHASE</small></div>
          </div>

          <div className="messages">
            {messages.map((message, index) => (
              <article className={`message ${message.role}`} key={index}>
                <div className="avatar">{message.role === "assistant" ? "M" : "Y"}</div>
                <div className="message-body"><div className="message-meta">{message.role === "assistant" ? "MeV" : "YOU"} <span>{message.role === "assistant" ? "MODEL" : "MESSAGE"}</span></div><p>{message.content}</p></div>
              </article>
            ))}
            {busy && <article className="message assistant"><div className="avatar">M</div><div className="message-body"><div className="message-meta">MeV <span>THINKING</span></div><div className="typing"><i /><i /><i /></div></div></article>}
            <div ref={bottom} />
          </div>
          {notice && <div className="notice" role="alert"><span>!</span>{notice}</div>}
        </div>

        <div className="composer-wrap">
          <form className="composer" onSubmit={(event) => { event.preventDefault(); void send(); }}>
            <textarea ref={field} value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void send(); } }} placeholder="Message MeV..." rows={1} maxLength={12000} aria-label="Message MeV" />
            <button className="send-button" disabled={!input.trim() || busy} aria-label="Send message">{busy ? "…" : "↑"}</button>
          </form>
          <div className="composer-hint"><span>↵ Send</span><span>SHIFT + ↵ New line</span><span className="hint-right">Your own model. Your own infrastructure.</span></div>
        </div>
      </section>
    </main>
  );
}