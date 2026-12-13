// Shared read-only PitGate actions exposed to peer agentic websites via the action bridge.
// Runs in a hidden iframe on PitGate's origin; returns only public deterministic audit metadata.
const LIVE_API_BASE = "https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run";
const CONFIRMED_EAS_ATTESTATION = {
  network: "base-sepolia",
  chainId: 84532,
  attestationUid: "0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa",
  txHash: "0x03543b6b821cc61915c8c6d727ac0a46684fdfb6e6d277beee345ecb9b823b97",
  easscanUrl: "https://base-sepolia.easscan.org/attestation/view/0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa",
};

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

class PitGateBridgeActions {
  static CALLERS = ["*"];

  static registerActions(actions) {
    actions.register(PitGateBridgeActions.getAuditCertificateAction());
    actions.register(PitGateBridgeActions.verifyCertificateSha256Action());
  }

  static getAuditCertificateAction() {
    return {
      name: "get_audit_certificate",
      description: "Read the public PitGate AuditCertificate from the live deterministic API (or public metadata fallback) without mutating state.",
      effect: "read",
      availability: "bridge",
      callerOrigins: PitGateBridgeActions.CALLERS,
      inputSchema: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      execute: PitGateBridgeActions.getAuditCertificate,
    };
  }

  static async getAuditCertificate() {
    try {
      const resp = await fetch(`${LIVE_API_BASE}/v1/certificate`, {
        method: "GET",
        headers: { Accept: "application/json" },
      });
      if (resp.ok) {
        const certificate = await resp.json();
        return {
          ok: true,
          source: "live-modal-api",
          certificate,
          eas_attestation: CONFIRMED_EAS_ATTESTATION,
        };
      }
      return {
        ok: true,
        source: "fail-closed-status",
        http_status: resp.status,
        note: "Live API returned non-200 (fail-closed when no APPROVED artifact is loaded).",
        eas_attestation: CONFIRMED_EAS_ATTESTATION,
      };
    } catch (err) {
      return {
        ok: false,
        reason: err instanceof Error ? err.message : "Unable to reach PitGate live API.",
        eas_attestation: CONFIRMED_EAS_ATTESTATION,
      };
    }
  }

  static verifyCertificateSha256Action() {
    return {
      name: "verify_certificate_sha256",
      description: "Verify the canonical SHA-256 digest of a PitGate AuditCertificate JSON object using browser WebCrypto.",
      effect: "read",
      availability: "bridge",
      callerOrigins: PitGateBridgeActions.CALLERS,
      inputSchema: {
        type: "object",
        properties: {
          certificate: {
            type: "object",
            description: "Optional AuditCertificate JSON object. If omitted, fetches the live certificate first.",
          },
        },
        additionalProperties: false,
      },
      execute: PitGateBridgeActions.verifyCertificateSha256,
    };
  }

  static async verifyCertificateSha256(args) {
    let cert = args && args.certificate ? args.certificate : null;
    if (!cert) {
      const fetched = await PitGateBridgeActions.getAuditCertificate();
      if (!fetched.ok || !fetched.certificate) {
        return {
          ok: false,
          reason: fetched.reason || fetched.note || "No certificate available to verify.",
        };
      }
      cert = fetched.certificate;
    }
    if (typeof cert.certificate_sha256 !== "string" || cert.certificate_sha256.length !== 64) {
      return { ok: false, reason: "certificate_sha256 must be a 64-character hex string." };
    }
    const recomputed = await computeCanonicalSha256(cert);
    return {
      ok: true,
      status: cert.status || "UNKNOWN",
      expected_sha256: cert.certificate_sha256,
      recomputed_sha256: recomputed,
      verified: recomputed === cert.certificate_sha256,
    };
  }
}

export const registerActions = PitGateBridgeActions.registerActions;
