// Registers PitGate's browser-local SPA actions with the Open Agentic Web runtime.
// Connects to window.__PITGATE_BRIDGE__ exported by frontend/src/App.tsx.

function getBridge() {
  if (typeof window !== "undefined" && window.__PITGATE_BRIDGE__) {
    return window.__PITGATE_BRIDGE__;
  }
  return null;
}

function sortKeysDeep(value) {
  if (Array.isArray(value)) {
    return value.map(sortKeysDeep);
  }
  if (value !== null && typeof value === "object") {
    const out = {};
    for (const key of Object.keys(value).sort()) {
      out[key] = sortKeysDeep(value[key]);
    }
    return out;
  }
  return value;
}

async function computeCanonicalSha256(cert) {
  const payload = {};
  for (const [k, v] of Object.entries(cert)) {
    if (k !== "certificate_sha256") {
      payload[k] = v;
    }
  }
  const canonical = JSON.stringify(sortKeysDeep(payload));
  const encoded = new TextEncoder().encode(canonical);
  const digestBuf = await crypto.subtle.digest("SHA-256", encoded);
  return Array.from(new Uint8Array(digestBuf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

class PitGateSiteActions {
  static registerActions(actions) {
    actions.register(PitGateSiteActions.getAuditCertificateAction());
    actions.register(PitGateSiteActions.verifyCertificateSha256Action());
    actions.register(PitGateSiteActions.runFunnelScanAction());
    actions.register(PitGateSiteActions.runWhatIfScenarioAction());
  }

  static getAuditCertificateAction() {
    return {
      name: "get_audit_certificate",
      description: "Read the active PitGate AuditCertificate, operating mode, UTC as_of_time, and Base Sepolia EAS attestation proof from the dashboard. Call this before answering certificate or firewall status questions.",
      effect: "read",
      inputSchema: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      execute: PitGateSiteActions.getAuditCertificate,
    };
  }

  static getAuditCertificate() {
    const bridge = getBridge();
    if (!bridge) {
      return { ok: false, reason: "PitGate dashboard bridge is not mounted yet." };
    }
    return {
      ok: true,
      ...bridge.getAuditCertificate(),
    };
  }

  static verifyCertificateSha256Action() {
    return {
      name: "verify_certificate_sha256",
      description: "Recompute and verify the canonical SHA-256 digest of the active PitGate AuditCertificate in the browser via WebCrypto.",
      effect: "read",
      inputSchema: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      execute: PitGateSiteActions.verifyCertificateSha256,
    };
  }

  static async verifyCertificateSha256() {
    const bridge = getBridge();
    if (!bridge) {
      return { ok: false, reason: "PitGate dashboard bridge is not mounted yet." };
    }
    const snapshot = bridge.getAuditCertificate();
    const cert = snapshot && snapshot.certificate ? snapshot.certificate : null;
    if (!cert || typeof cert.certificate_sha256 !== "string") {
      return { ok: false, reason: "Active certificate is missing a certificate_sha256 digest." };
    }
    const recomputed = await computeCanonicalSha256(cert);
    return {
      ok: true,
      status: cert.status,
      model_id: cert.model_id,
      expected_sha256: cert.certificate_sha256,
      recomputed_sha256: recomputed,
      verified: recomputed === cert.certificate_sha256,
    };
  }

  static runFunnelScanAction() {
    return {
      name: "run_funnel_scan",
      description: "Run or read the Point-in-Time Pre-LLM Funnel scan on the dashboard at the active UTC as_of_time and optional threshold.",
      effect: "read",
      inputSchema: {
        type: "object",
        properties: {
          threshold: {
            type: "number",
            minimum: 0.05,
            maximum: 0.99,
            description: "Optional calibrated score threshold for the Pre-LLM Funnel.",
          },
          symbol: {
            type: "string",
            description: "Optional symbol to highlight (for example BTC-PERP or ETH-PERP).",
          },
        },
        additionalProperties: false,
      },
      execute: PitGateSiteActions.runFunnelScan,
    };
  }

  static runFunnelScan(args) {
    const bridge = getBridge();
    if (!bridge) {
      return { ok: false, reason: "PitGate dashboard bridge is not mounted yet." };
    }
    return {
      ok: true,
      ...bridge.runFunnelScan(args || {}),
    };
  }

  static runWhatIfScenarioAction() {
    return {
      name: "run_what_if_scenario",
      description: "Evaluate [p05, p95]-bounded counterfactual feature overrides for a symbol on the dashboard and return score delta, clamping status, and decision flip outcome.",
      effect: "read",
      inputSchema: {
        type: "object",
        properties: {
          symbol: {
            type: "string",
            description: "Symbol to simulate (defaults to the currently selected symbol).",
          },
          overrides: {
            type: "object",
            description: "Map of numeric feature overrides to clamp to [p05, p95] and evaluate.",
          },
        },
        additionalProperties: false,
      },
      execute: PitGateSiteActions.runWhatIfScenario,
    };
  }

  static runWhatIfScenario(args) {
    const bridge = getBridge();
    if (!bridge) {
      return { ok: false, reason: "PitGate dashboard bridge is not mounted yet." };
    }
    return {
      ok: true,
      ...bridge.runWhatIfScenario(args || {}),
    };
  }
}

export const registerActions = PitGateSiteActions.registerActions;
