import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  const endpoint = process.env.MEV_INFERENCE_URL?.replace(/\/$/, "");
  if (!endpoint) {
    return NextResponse.json({ status: "not_configured", message: "Inference endpoint is not configured." }, { status: 200 });
  }
  try {
    const response = await fetch(`${endpoint}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
    });
    const data = await response.json().catch(() => ({}));
    return NextResponse.json({ status: response.ok ? data.status ?? "unknown" : "unavailable" }, { status: 200 });
  } catch {
    return NextResponse.json({ status: "unreachable" }, { status: 200 });
  }
}
