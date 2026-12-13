import type {
  AuditCertificate,
  ScanRequest,
  ScanResponse,
  WhatIfRequest,
  WhatIfResult,
} from "../types/pitgate";

export class PitGateApiError extends Error {
  readonly status: number | null;
  readonly detail: string;

  constructor(message: string, status: number | null, detail?: string) {
    super(message);
    this.name = "PitGateApiError";
    this.status = status;
    this.detail = detail ?? message;
  }
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, "");
}

async function requestJson<T>(
  baseUrl: string,
  path: string,
  init?: RequestInit
): Promise<T> {
  const url = `${normalizeBaseUrl(baseUrl)}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    const reason =
      err instanceof Error ? err.message : "Network request failed";
    throw new PitGateApiError(
      `Unable to reach PitGate API at ${normalizeBaseUrl(baseUrl)} (${reason}).`,
      null,
      reason
    );
  }

  if (!response.ok) {
    let detail = response.statusText || `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail !== undefined) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // Keep statusText fallback when error body is not JSON
    }
    const prefix =
      response.status === 503
        ? "PitGate fail-closed (503 Service Unavailable)"
        : `PitGate API error (HTTP ${response.status})`;
    throw new PitGateApiError(`${prefix}: ${detail}`, response.status, detail);
  }

  return (await response.json()) as T;
}

export function fetchCertificate(baseUrl: string): Promise<AuditCertificate> {
  return requestJson<AuditCertificate>(baseUrl, "/v1/certificate", {
    method: "GET",
  });
}

export function postScan(
  baseUrl: string,
  payload: ScanRequest
): Promise<ScanResponse> {
  return requestJson<ScanResponse>(baseUrl, "/v1/scan", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function postWhatIf(
  baseUrl: string,
  payload: WhatIfRequest
): Promise<WhatIfResult> {
  return requestJson<WhatIfResult>(baseUrl, "/v1/what-if", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
