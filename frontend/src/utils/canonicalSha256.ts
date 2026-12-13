/**
 * Zero-server, zero-dependency WebCrypto SHA-256 canonical JSON verifier.
 *
 * Mirrors Python's `pitgate.firewall.gate.verify_certificate_signature`:
 *   json.dumps(unsigned_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
 *
 * Preserves raw numeric lexemes from the input JSON text (e.g. `1.0`, `0.0`)
 * so JavaScript's `JSON.stringify` float normalization never causes false hash mismatches.
 */

export type VerificationStatus =
  | "VERIFIED"
  | "TAMPERED"
  | "INVALID"
  | "UNSUPPORTED";

export interface CertificateVerificationResult {
  status: VerificationStatus;
  declaredSha256: string | null;
  computedSha256: string | null;
  canonicalPayload: string | null;
  modelId: string | null;
  certificateStatus: string | null;
  issuedAtUtc: string | null;
  error: string | null;
}

type JsonAst =
  | { kind: "null" }
  | { kind: "boolean"; value: boolean }
  | { kind: "number"; raw: string }
  | { kind: "string"; value: string }
  | { kind: "array"; items: JsonAst[] }
  | { kind: "object"; entries: Map<string, JsonAst> };

class RawJsonParser {
  private readonly src: string;
  private pos: number;

  constructor(src: string) {
    this.src = src;
    this.pos = 0;
  }

  parse(): JsonAst {
    this.skipWhitespace();
    const value = this.parseValue();
    this.skipWhitespace();
    if (this.pos !== this.src.length) {
      throw new SyntaxError(
        `Unexpected trailing character at position ${this.pos}`
      );
    }
    return value;
  }

  private skipWhitespace(): void {
    while (this.pos < this.src.length) {
      const ch = this.src.charCodeAt(this.pos);
      if (ch === 0x20 || ch === 0x09 || ch === 0x0a || ch === 0x0d) {
        this.pos += 1;
      } else {
        break;
      }
    }
  }

  private parseValue(): JsonAst {
    this.skipWhitespace();
    if (this.pos >= this.src.length) {
      throw new SyntaxError("Unexpected end of JSON input");
    }
    const ch = this.src[this.pos];
    if (ch === "{") return this.parseObject();
    if (ch === "[") return this.parseArray();
    if (ch === '"') return { kind: "string", value: this.parseString() };
    if (ch === "t") return this.parseLiteral("true", { kind: "boolean", value: true });
    if (ch === "f") return this.parseLiteral("false", { kind: "boolean", value: false });
    if (ch === "n") return this.parseLiteral("null", { kind: "null" });
    if (ch === "-" || (ch >= "0" && ch <= "9")) return this.parseNumber();
    throw new SyntaxError(`Unexpected token '${ch}' at position ${this.pos}`);
  }

  private parseLiteral(expected: string, node: JsonAst): JsonAst {
    if (this.src.slice(this.pos, this.pos + expected.length) !== expected) {
      throw new SyntaxError(`Expected '${expected}' at position ${this.pos}`);
    }
    this.pos += expected.length;
    return node;
  }

  private parseString(): string {
    const start = this.pos;
    if (this.src[this.pos] !== '"') {
      throw new SyntaxError(`Expected '"' at position ${this.pos}`);
    }
    this.pos += 1;
    while (this.pos < this.src.length) {
      const ch = this.src[this.pos];
      if (ch === "\\") {
        this.pos += 2;
        continue;
      }
      if (ch === '"') {
        this.pos += 1;
        const rawSlice = this.src.slice(start, this.pos);
        return JSON.parse(rawSlice) as string;
      }
      this.pos += 1;
    }
    throw new SyntaxError("Unterminated JSON string");
  }

  private parseNumber(): JsonAst {
    const start = this.pos;
    if (this.src[this.pos] === "-") {
      this.pos += 1;
    }
    if (this.pos >= this.src.length) {
      throw new SyntaxError(`Invalid number at position ${start}`);
    }
    if (this.src[this.pos] === "0") {
      this.pos += 1;
    } else if (this.src[this.pos] >= "1" && this.src[this.pos] <= "9") {
      while (
        this.pos < this.src.length &&
        this.src[this.pos] >= "0" &&
        this.src[this.pos] <= "9"
      ) {
        this.pos += 1;
      }
    } else {
      throw new SyntaxError(`Invalid number at position ${start}`);
    }

    if (this.pos < this.src.length && this.src[this.pos] === ".") {
      this.pos += 1;
      const fracStart = this.pos;
      while (
        this.pos < this.src.length &&
        this.src[this.pos] >= "0" &&
        this.src[this.pos] <= "9"
      ) {
        this.pos += 1;
      }
      if (this.pos === fracStart) {
        throw new SyntaxError(`Invalid fractional number at position ${start}`);
      }
    }

    if (
      this.pos < this.src.length &&
      (this.src[this.pos] === "e" || this.src[this.pos] === "E")
    ) {
      this.pos += 1;
      if (
        this.pos < this.src.length &&
        (this.src[this.pos] === "+" || this.src[this.pos] === "-")
      ) {
        this.pos += 1;
      }
      const expStart = this.pos;
      while (
        this.pos < this.src.length &&
        this.src[this.pos] >= "0" &&
        this.src[this.pos] <= "9"
      ) {
        this.pos += 1;
      }
      if (this.pos === expStart) {
        throw new SyntaxError(`Invalid exponent in number at position ${start}`);
      }
    }

    const raw = this.src.slice(start, this.pos);
    return { kind: "number", raw };
  }

  private parseArray(): JsonAst {
    this.pos += 1; // '['
    const items: JsonAst[] = [];
    this.skipWhitespace();
    if (this.pos < this.src.length && this.src[this.pos] === "]") {
      this.pos += 1;
      return { kind: "array", items };
    }
    while (this.pos < this.src.length) {
      items.push(this.parseValue());
      this.skipWhitespace();
      if (this.pos < this.src.length && this.src[this.pos] === ",") {
        this.pos += 1;
        continue;
      }
      if (this.pos < this.src.length && this.src[this.pos] === "]") {
        this.pos += 1;
        return { kind: "array", items };
      }
      throw new SyntaxError(`Expected ',' or ']' at position ${this.pos}`);
    }
    throw new SyntaxError("Unterminated JSON array");
  }

  private parseObject(): JsonAst {
    this.pos += 1; // '{'
    const entries = new Map<string, JsonAst>();
    this.skipWhitespace();
    if (this.pos < this.src.length && this.src[this.pos] === "}") {
      this.pos += 1;
      return { kind: "object", entries };
    }
    while (this.pos < this.src.length) {
      this.skipWhitespace();
      if (this.src[this.pos] !== '"') {
        throw new SyntaxError(`Expected object key at position ${this.pos}`);
      }
      const key = this.parseString();
      this.skipWhitespace();
      if (this.src[this.pos] !== ":") {
        throw new SyntaxError(`Expected ':' at position ${this.pos}`);
      }
      this.pos += 1;
      const val = this.parseValue();
      entries.set(key, val);
      this.skipWhitespace();
      if (this.pos < this.src.length && this.src[this.pos] === ",") {
        this.pos += 1;
        continue;
      }
      if (this.pos < this.src.length && this.src[this.pos] === "}") {
        this.pos += 1;
        return { kind: "object", entries };
      }
      throw new SyntaxError(`Expected ',' or '}' at position ${this.pos}`);
    }
    throw new SyntaxError("Unterminated JSON object");
  }
}

function escapeJsonAsciiString(value: string): string {
  let out = '"';
  for (let i = 0; i < value.length; i += 1) {
    const ch = value[i];
    const code = value.charCodeAt(i);
    if (ch === '"') {
      out += '\\"';
    } else if (ch === "\\") {
      out += "\\\\";
    } else if (ch === "\b") {
      out += "\\b";
    } else if (ch === "\f") {
      out += "\\f";
    } else if (ch === "\n") {
      out += "\\n";
    } else if (ch === "\r") {
      out += "\\r";
    } else if (ch === "\t") {
      out += "\\t";
    } else if (code < 0x20 || code >= 0x80) {
      out += `\\u${code.toString(16).padStart(4, "0")}`;
    } else {
      out += ch;
    }
  }
  out += '"';
  return out;
}

function serializeCanonicalAst(
  node: JsonAst,
  excludeTopLevelKey: string | null = null
): string {
  switch (node.kind) {
    case "null":
      return "null";
    case "boolean":
      return node.value ? "true" : "false";
    case "number":
      return node.raw;
    case "string":
      return escapeJsonAsciiString(node.value);
    case "array":
      return `[${node.items.map((item) => serializeCanonicalAst(item)).join(",")}]`;
    case "object": {
      const keys = Array.from(node.entries.keys())
        .filter((k) => k !== excludeTopLevelKey)
        .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      const parts = keys.map((key) => {
        const val = node.entries.get(key) as JsonAst;
        return `${escapeJsonAsciiString(key)}:${serializeCanonicalAst(val)}`;
      });
      return `{${parts.join(",")}}`;
    }
  }
}

export function canonicalizeUnsignedCertificateJson(rawJson: string): {
  canonicalPayload: string;
  declaredSha256: string;
  modelId: string | null;
  certificateStatus: string | null;
  issuedAtUtc: string | null;
} {
  const ast = new RawJsonParser(rawJson).parse();
  if (ast.kind !== "object") {
    throw new Error("Certificate JSON must be a top-level JSON object.");
  }

  const shaNode = ast.entries.get("certificate_sha256");
  if (!shaNode || shaNode.kind !== "string") {
    throw new Error(
      "Missing or invalid string field 'certificate_sha256' in certificate JSON."
    );
  }
  if (!/^[0-9a-f]{64}$/.test(shaNode.value)) {
    throw new Error(
      "Field 'certificate_sha256' must be a 64-character lowercase hexadecimal SHA-256 digest."
    );
  }

  const modelNode = ast.entries.get("model_id");
  const statusNode = ast.entries.get("status");
  const issuedNode = ast.entries.get("issued_at_utc");

  const canonicalPayload = serializeCanonicalAst(ast, "certificate_sha256");
  return {
    canonicalPayload,
    declaredSha256: shaNode.value,
    modelId: modelNode && modelNode.kind === "string" ? modelNode.value : null,
    certificateStatus:
      statusNode && statusNode.kind === "string" ? statusNode.value : null,
    issuedAtUtc:
      issuedNode && issuedNode.kind === "string" ? issuedNode.value : null,
  };
}

export async function verifyCertificateJsonOffline(
  rawJson: string
): Promise<CertificateVerificationResult> {
  const subtle =
    typeof window !== "undefined" ? window.crypto?.subtle : undefined;
  if (!subtle) {
    return {
      status: "UNSUPPORTED",
      declaredSha256: null,
      computedSha256: null,
      canonicalPayload: null,
      modelId: null,
      certificateStatus: null,
      issuedAtUtc: null,
      error:
        "WebCrypto API (window.crypto.subtle) is unavailable in this browser context. Serve over HTTPS or localhost to verify SHA-256 certificates offline.",
    };
  }

  const trimmed = rawJson.trim();
  if (!trimmed) {
    return {
      status: "INVALID",
      declaredSha256: null,
      computedSha256: null,
      canonicalPayload: null,
      modelId: null,
      certificateStatus: null,
      issuedAtUtc: null,
      error: "Paste or drop an audit_certificate.json file to verify.",
    };
  }

  try {
    const parsed = canonicalizeUnsignedCertificateJson(trimmed);
    const bytes = new TextEncoder().encode(parsed.canonicalPayload);
    const digestBuffer = await subtle.digest("SHA-256", bytes);
    const computedSha256 = Array.from(new Uint8Array(digestBuffer))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");

    const matched = computedSha256 === parsed.declaredSha256;
    return {
      status: matched ? "VERIFIED" : "TAMPERED",
      declaredSha256: parsed.declaredSha256,
      computedSha256,
      canonicalPayload: parsed.canonicalPayload,
      modelId: parsed.modelId,
      certificateStatus: parsed.certificateStatus,
      issuedAtUtc: parsed.issuedAtUtc,
      error: matched
        ? null
        : "Canonical SHA-256 mismatch: one or more fields were altered after signing.",
    };
  } catch (err) {
    const msg =
      err instanceof Error ? err.message : "Failed to parse certificate JSON.";
    return {
      status: "INVALID",
      declaredSha256: null,
      computedSha256: null,
      canonicalPayload: null,
      modelId: null,
      certificateStatus: null,
      issuedAtUtc: null,
      error: msg,
    };
  }
}
