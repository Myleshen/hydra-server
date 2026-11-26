import { describe, expect, test } from "bun:test";
import { buildAiRegistry } from "../../../src/modules/ai";
import {
  OPENCODE_GO_USER_AGENT,
  type ProviderFetch,
  resolveEmbeddingApiKey,
  withOpenCodeGoHeaders,
} from "../../../src/modules/ai/providers";
import { testConfig } from "../../helpers";

function recordingFetch(): { fetch: ProviderFetch; calls: RequestInit[] } {
  const calls: RequestInit[] = [];
  const fake = async (_input: string | URL | Request, init?: RequestInit) => {
    calls.push(init ?? {});
    return new Response("{}");
  };
  return { fetch: fake as ProviderFetch, calls };
}

const url = "https://opencode.ai/zen/go/v1/chat/completions";
const header = (init: RequestInit | undefined, name: string): string | null =>
  new Headers(init?.headers).get(name);

describe("OpenCode Go requests", () => {
  test("tag each call with a stable session and a user agent", async () => {
    const { fetch, calls } = recordingFetch();
    const tagged = withOpenCodeGoHeaders(fetch, "https://opencode.ai/zen/go/v1");

    await tagged(url, { method: "POST", body: '{"messages":[{"role":"user","content":"hi"}]}' });
    await tagged(url, { method: "POST", body: '{"messages":[{"role":"user","content":"hi"}]}' });
    await tagged(url, { method: "POST", body: '{"messages":[{"role":"user","content":"bye"}]}' });

    const session = header(calls[0], "x-opencode-session");
    expect(session).toMatch(/^[a-f0-9]{64}$/);
    expect(header(calls[1], "x-opencode-session")).toBe(session);
    expect(header(calls[2], "x-opencode-session")).not.toBe(session);
    expect(header(calls[0], "user-agent")).toBe(OPENCODE_GO_USER_AGENT);
  });

  test("leave other endpoints alone", async () => {
    const { fetch, calls } = recordingFetch();
    const plain = withOpenCodeGoHeaders(fetch, "https://api.openai.com/v1");
    expect(plain).toBe(fetch);

    await plain(url, { method: "POST", body: "{}" });
    expect(header(calls[0], "x-opencode-session")).toBeNull();
  });
});

describe("embedding credentials", () => {
  test("use their own key, never the chat key of a custom endpoint", () => {
    expect(
      resolveEmbeddingApiKey({ embeddingApiKey: "ollama", openaiApiKey: "go", openaiBaseUrl: "x" }),
    ).toBe("ollama");
    expect(
      resolveEmbeddingApiKey({ embeddingApiKey: null, openaiApiKey: "go", openaiBaseUrl: "x" }),
    ).toBeNull();
    expect(
      resolveEmbeddingApiKey({
        embeddingApiKey: null,
        openaiApiKey: "sk-openai",
        openaiBaseUrl: null,
      }),
    ).toBe("sk-openai");
  });

  test("take the configured embedding model", () => {
    const { registry } = buildAiRegistry(
      testConfig({ OPENAI_EMBEDDING_MODEL: "nomic-embed-text" }).ai,
      "selfhost",
    );
    expect(registry.embedQuery.modelId).toBe("nomic-embed-text");
  });
});
