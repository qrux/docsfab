// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Which engine holds the conversation with the model. DocsFab's steps, prompts,
 * tools, and reply checks are the same under each; only the loop between "here
 * is the prompt" and "here is the final reply" changes.
 *
 * - `pi` (default): DocsFab's own Pi session over a provider API and its key.
 * - `claude-agent-sdk`: the Claude Agent SDK, signed in with a Claude plan. No
 *   provider connection opens under it, so no API key is ever used.
 */
export const CONVERSATION_ENGINE_ENVIRONMENT_VARIABLE = "DOCSFAB_ENGINE";
export const CONVERSATION_ENGINES = ["pi", "claude-agent-sdk"] as const;
export type ConversationEngineId = (typeof CONVERSATION_ENGINES)[number];

export function resolveConversationEngine(
  environment: NodeJS.ProcessEnv = process.env,
): ConversationEngineId {
  const value = environment[CONVERSATION_ENGINE_ENVIRONMENT_VARIABLE]?.trim();
  if (!value) return "pi";
  const engine = CONVERSATION_ENGINES.find((candidate) => candidate === value);
  if (!engine) {
    throw new Error(
      `${CONVERSATION_ENGINE_ENVIRONMENT_VARIABLE} must be one of: ${CONVERSATION_ENGINES.join(", ")}.`,
    );
  }
  return engine;
}
