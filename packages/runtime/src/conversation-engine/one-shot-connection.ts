// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The connection DocsFab's one-shot calls (request reading, the first pass, the
 * judges) receive under the `claude-agent-sdk` engine. It answers
 * `completeSimple` and nothing else: a caller that would open a provider session
 * is refused, so no request can reach a provider API.
 */
import type { BoundModelExecutionProfile } from "../model/configuration.js";
import type { ModelConnection } from "../model/provider.js";
import { converseWithClaudeAgentSdk } from "./claude-agent-sdk.js";

const ONE_SHOT_TIMEOUT_MS = 600_000;

interface OneShotContext {
  readonly systemPrompt?: string;
  readonly messages: readonly { readonly content: unknown }[];
}

function messageText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block: { type?: unknown; text?: unknown }) =>
      block?.type === "text" && typeof block.text === "string" ? block.text : "",
    )
    .join("");
}

export function createClaudeAgentSdkConnection(
  profile: BoundModelExecutionProfile,
): ModelConnection {
  const refuse = () => {
    throw new Error(
      "The claude-agent-sdk engine is selected, so DocsFab opens no provider session.",
    );
  };
  const runtime = {
    streamSimple: refuse,
    stream: refuse,
    async completeSimple(
      _model: unknown,
      context: OneShotContext,
      options?: { maxTokens?: number; signal?: AbortSignal; timeoutMs?: number },
    ) {
      const reply = await converseWithClaudeAgentSdk({
        system: context.systemPrompt ?? "",
        prompt: context.messages.map((message) => messageText(message.content)).join("\n\n"),
        model: profile.modelId,
        tools: [],
        // These calls keep thinking off unless the operator asked for it, as under Pi.
        thinking: profile.reasoningSetByOperator === true && profile.profile.reasoning,
        effort: profile.reasoningEffort,
        maxTurns: 1,
        maxOutputTokens: options?.maxTokens ?? profile.profile.maxOutputTokens,
        timeoutMs: options?.timeoutMs ?? ONE_SHOT_TIMEOUT_MS,
        signal: options?.signal,
      });
      const { input, output, cacheRead, cacheWrite } = reply.usage;
      return {
        role: "assistant",
        content: [{ type: "text", text: reply.text }],
        api: profile.apiFormat,
        provider: profile.providerId,
        model: profile.modelId,
        stopReason: "stop",
        timestamp: Date.now(),
        usage: {
          input,
          output,
          cacheRead,
          cacheWrite,
          totalTokens: input + output + cacheRead + cacheWrite,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
      };
    },
  };
  return {
    runtime,
    model: { id: profile.modelId, provider: profile.providerId },
    reportUsageCost: false,
  } as unknown as ModelConnection;
}
