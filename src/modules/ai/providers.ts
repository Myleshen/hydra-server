/**
 * Builds ai-sdk models whose HTTP goes through deps.fetch (OutboundFetch), so
 * every provider call has a deadline and tests can fake the upstream.
 */
import { createHash } from "node:crypto";
import { createGroq } from "@ai-sdk/groq";
import { createOpenAI } from "@ai-sdk/openai";
import { createTypeSafeAi } from "@ai-sdk/typesafe-ai";
import type { EmbeddingModel, Experimental_DecisionModel, LanguageModel } from "ai";
import type { Config } from "../../config";
import { Unavailable } from "../../lib/errors";
import type { OutboundFetch, OutboundInit } from "../../lib/http";
import type { AiFeature, ModelEntry } from "./registry";

export type ProviderFetch = typeof globalThis.fetch;

/**
 * Adapts OutboundFetch to the `fetch` option that ai-sdk providers take.
 * Each request gets `timeoutMs`; the provider's own abort signal is kept.
 */
export function toProviderFetch(fetch: OutboundFetch, timeoutMs: number): ProviderFetch {
  const adapted = async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    let url: string | URL;
    let base: RequestInit = {};
    if (input instanceof Request) {
      url = input.url;
      base = {
        method: input.method,
        headers: input.headers,
        body: input.body === null ? null : await input.text(),
        signal: input.signal,
      };
    } else {
      url = input;
    }
    const { signal, ...rest } = { ...base, ...init };
    const outbound: OutboundInit = { ...rest, timeoutMs };
    if (signal) outbound.signal = signal;
    return fetch(url, outbound);
  };
  return Object.assign(adapted, {
    preconnect: (): void => {},
  }) as ProviderFetch;
}

/** Turns registry entries into ai-sdk models. Injectable for tests. */
export interface AiModelFactory {
  /** Throws Unavailable when the provider has no API key. */
  languageModel(entry: ModelEntry): LanguageModel;
  /** Throws Unavailable when no embedding key is configured. */
  embeddingModel(entry: ModelEntry): EmbeddingModel;
  /** Throws Unavailable when TYPESAFE_AI_API_KEY is missing. */
  decisionModel(entry: ModelEntry): Experimental_DecisionModel;
}

export const AI_NOT_CONFIGURED = "AI is not configured on this server";
export const EMBEDDINGS_NOT_CONFIGURED = "Embeddings are not configured on this server";

const OPENCODE_GO_HOST = "opencode.ai";
const OPENCODE_GO_PATH = "/zen/go";
export const OPENCODE_GO_USER_AGENT = "hydra-server/1.0";

/** True when the OpenAI-compatible endpoint is OpenCode Go's. */
export function isOpenCodeGoEndpoint(baseURL: string | null): boolean {
  if (!baseURL) return false;
  try {
    const url = new URL(baseURL);
    return (
      url.hostname === OPENCODE_GO_HOST &&
      (url.pathname === OPENCODE_GO_PATH || url.pathname.startsWith(`${OPENCODE_GO_PATH}/`))
    );
  } catch {
    return false;
  }
}

/**
 * The key embeddings use: their own, or the chat key when both target OpenAI.
 * A custom chat endpoint need not serve embeddings, so its key is never sent
 * to api.openai.com.
 */
export function resolveEmbeddingApiKey(
  ai: Pick<Config["ai"], "openaiApiKey" | "openaiBaseUrl"> & { embeddingApiKey?: string | null },
): string | null {
  return ai.embeddingApiKey ?? (ai.openaiBaseUrl ? null : ai.openaiApiKey);
}

/**
 * OpenCode Go asks for a session id and a User-Agent. The body identifies the
 * conversation, so retries of the same call share a session and reuse works.
 */
export function withOpenCodeGoHeaders(fetch: ProviderFetch, baseURL: string | null): ProviderFetch {
  if (!isOpenCodeGoEndpoint(baseURL)) return fetch;
  const tagged = async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const body = typeof init?.body === "string" ? init.body : "";
    const headers = new Headers(init?.headers);
    headers.set("user-agent", OPENCODE_GO_USER_AGENT);
    headers.set("x-opencode-session", createHash("sha256").update(body).digest("hex"));
    return fetch(input, { ...init, headers });
  };
  return Object.assign(tagged, { preconnect: (): void => {} }) as ProviderFetch;
}

/**
 * The real providers. Models are cached per feature because each feature has
 * its own request timeout baked into its fetch adapter.
 */
export function createProviderModelFactory(
  ai: Pick<Config["ai"], "groqApiKey" | "openaiApiKey" | "openaiBaseUrl"> & {
    embeddingApiKey?: string | null;
    embeddingBaseUrl?: string | null;
    typesafeApiKey?: string | null;
  },
  fetch: OutboundFetch,
): AiModelFactory {
  const languageCache = new Map<AiFeature, LanguageModel>();
  const embeddingCache = new Map<AiFeature, EmbeddingModel>();
  const decisionCache = new Map<AiFeature, Experimental_DecisionModel>();
  return {
    languageModel(entry) {
      const cached = languageCache.get(entry.feature);
      if (cached) return cached;
      const providerFetch = withOpenCodeGoHeaders(
        toProviderFetch(fetch, entry.timeoutMs),
        ai.openaiBaseUrl,
      );
      let model: LanguageModel;
      if (entry.provider === "groq") {
        if (!ai.groqApiKey) throw new Unavailable(AI_NOT_CONFIGURED);
        model = createGroq({ apiKey: ai.groqApiKey, fetch: providerFetch })(entry.modelId);
      } else {
        if (!ai.openaiApiKey) throw new Unavailable(AI_NOT_CONFIGURED);
        // Chat Completions, not the provider's default Responses API:
        // AI_PROVIDER=openai promises any OpenAI-compatible base URL,
        // and most compatible servers (vLLM, Ollama, LM Studio) only implement
        // /chat/completions. api.openai.com serves both.
        model = createOpenAI({
          apiKey: ai.openaiApiKey,
          ...(ai.openaiBaseUrl ? { baseURL: ai.openaiBaseUrl } : {}),
          fetch: providerFetch,
        }).chat(entry.modelId);
      }
      languageCache.set(entry.feature, model);
      return model;
    },
    embeddingModel(entry) {
      const cached = embeddingCache.get(entry.feature);
      if (cached) return cached;
      // A custom chat endpoint (such as OpenCode Go) need not serve embeddings,
      // so its key is never sent to api.openai.com.
      const apiKey = resolveEmbeddingApiKey(ai);
      if (!apiKey) throw new Unavailable(EMBEDDINGS_NOT_CONFIGURED);
      const model = createOpenAI({
        apiKey,
        ...(ai.embeddingBaseUrl ? { baseURL: ai.embeddingBaseUrl } : {}),
        fetch: toProviderFetch(fetch, entry.timeoutMs),
      }).embedding(entry.modelId);
      embeddingCache.set(entry.feature, model);
      return model;
    },
    decisionModel(entry) {
      const cached = decisionCache.get(entry.feature);
      if (cached) return cached;
      if (!ai.typesafeApiKey) throw new Unavailable(AI_NOT_CONFIGURED);
      const model = createTypeSafeAi({
        apiKey: ai.typesafeApiKey,
        fetch: toProviderFetch(fetch, entry.timeoutMs),
      }).decisionModel(entry.modelId);
      decisionCache.set(entry.feature, model);
      return model;
    },
  };
}
