import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

type Message = { role: "user" | "assistant"; content: string };

export async function POST(request: NextRequest) {
  let body: { messages?: Message[] };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
  }

  const messages = body.messages;
  if (!Array.isArray(messages) || messages.length === 0 || messages.length > 40) {
    return NextResponse.json({ error: "Send between 1 and 40 messages." }, { status: 400 });
  }
  if (messages.some((m) => !m || !["user", "assistant"].includes(m.role) ||
      typeof m.content !== "string" || m.content.trim().length === 0 || m.content.length > 12000)) {
    return NextResponse.json({ error: "A message is invalid or too long." }, { status: 400 });
  }

  const endpoint = process.env.MEV_INFERENCE_URL?.replace(/\/$/, "");
  if (!endpoint) {
    return NextResponse.json({
      error: "MeV's model is not connected yet. Train a checkpoint and configure MEV_INFERENCE_URL to enable generation.",
      code: "MODEL_NOT_CONFIGURED",
    }, { status: 503 });
  }

  try {
    const headers = new Headers({ "content-type": "application/json" });
    if (process.env.MEV_INFERENCE_TOKEN) {
      headers.set("authorization", `Bearer ${process.env.MEV_INFERENCE_TOKEN}`);
    }
    const upstream = await fetch(`${endpoint}/chat`, {
      method: "POST",
      headers,
      body: JSON.stringify({ messages }),
      signal: AbortSignal.timeout(90000),
      cache: "no-store",
    });
    const data = await upstream.json().catch(() => ({}));
    if (!upstream.ok) {
      const detail = typeof data.detail === "string" ? data.detail :
        typeof data.error === "string" ? data.error : "MeV inference service returned an error.";
      return NextResponse.json({ error: detail }, { status: upstream.status });
    }
    if (typeof data.reply !== "string") {
      return NextResponse.json({ error: "MeV inference service returned an invalid response." }, { status: 502 });
    }
    return NextResponse.json({ reply: data.reply });
  } catch {
    return NextResponse.json({ error: "MeV's inference service could not be reached." }, { status: 502 });
  }
}
