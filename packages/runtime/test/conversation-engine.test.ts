// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** The engine switch, against a stand-in Agent SDK. No model, no network, no account. */
import { writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  AGENT_SDK_ENVIRONMENT_VARIABLE,
  ClaudePlanRequiredError,
  converseWithClaudeAgentSdk,
} from "../src/conversation-engine/claude-agent-sdk.js";
import {
  CONVERSATION_ENGINE_ENVIRONMENT_VARIABLE,
  resolveConversationEngine,
} from "../src/conversation-engine/select.js";
import { ClaudeAgentSdkHarness } from "../src/harness/claude-agent-sdk-harness.js";
import { createStepHarness } from "../src/harness/step-harness.js";
import { createModelConnection } from "../src/model/provider.js";
import { temporaryRoots } from "./helpers/temp.js";
import {
  boundStyleContext,
  createRepository,
  PiHarness,
  qualityDirectory,
  resetSharedTestState,
  skillCrateDirectory,
  stepInput,
  validModelConfig,
} from "./support/pi-harness-session-fixtures.js";

const temporaryDirectories = temporaryRoots();

interface FakeState {
  account: Record<string, string>;
  calls: { name: string; arguments: Record<string, unknown> }[];
  reply: string;
  options?: Record<string, any>;
  prompt?: string;
  tools?: { name: string }[];
  results: { isError?: boolean; content: { text: string }[] }[];
}

/** Speaks the parts of the SDK the engine uses, and calls the scripted tools over its MCP server. */
const FAKE_SDK = `
export function query({ prompt, options }) {
  const state = globalThis.__docsfabFakeAgentSdk;
  state.options = options;
  let closed = false;
  async function* run() {
    const first = await prompt[Symbol.asyncIterator]().next();
    if (closed || first.done) return;
    state.prompt = first.value.message.content;
    const server = Object.values(options.mcpServers)[0]?.instance;
    if (server) {
      const waiting = new Map();
      const transport = { async start() {}, async send(m) { waiting.get(m.id)(m.result); } };
      await server.connect(transport);
      let id = 0;
      const ask = (method, params) => new Promise((done) => {
        waiting.set(++id, done);
        transport.onmessage({ jsonrpc: "2.0", id, method, params });
      });
      await ask("initialize", {});
      state.tools = (await ask("tools/list", {})).tools;
      for (const call of state.calls) {
        yield { type: "assistant", parent_tool_use_id: null };
        state.results.push(await ask("tools/call", call));
      }
    }
    yield { type: "assistant", parent_tool_use_id: null };
    yield { type: "result", subtype: "success", is_error: false, result: state.reply, num_turns: 1,
      usage: { input_tokens: 3, output_tokens: 5, cache_read_input_tokens: 7, cache_creation_input_tokens: 11 } };
  }
  const iterator = run();
  return {
    [Symbol.asyncIterator]: () => iterator,
    accountInfo: async () => state.account,
    close() { closed = true; },
  };
}
`;

let state: FakeState;

beforeEach(async () => {
  const root = await temporaryDirectories.create("docsfab-engine-test-");
  const sdk = join(root, "sdk.mjs");
  await writeFile(sdk, FAKE_SDK);
  vi.stubEnv(AGENT_SDK_ENVIRONMENT_VARIABLE, sdk);
  vi.stubGlobal("fetch", async () => {
    throw new Error("The Agent SDK engine must not use the network itself.");
  });
  state = { account: { subscriptionType: "max" }, calls: [], reply: "Done.", results: [] };
  (globalThis as Record<string, unknown>).__docsfabFakeAgentSdk = state;
});

afterEach(resetSharedTestState);

function request(overrides: Partial<Parameters<typeof converseWithClaudeAgentSdk>[0]> = {}) {
  return {
    system: "System.",
    prompt: "Prompt.",
    model: "claude-test",
    tools: [],
    thinking: true,
    maxTurns: 3,
    maxOutputTokens: 1000,
    timeoutMs: 10_000,
    ...overrides,
  };
}

describe("conversation engine selection", () => {
  it("uses Pi unless the operator chose another engine, and refuses an unknown one", () => {
    const name = CONVERSATION_ENGINE_ENVIRONMENT_VARIABLE;
    expect(resolveConversationEngine({})).toBe("pi");
    expect(resolveConversationEngine({ [name]: "claude-agent-sdk" })).toBe("claude-agent-sdk");
    expect(() => resolveConversationEngine({ [name]: "other" })).toThrow(/must be one of/u);
  });
});

describe("Claude Agent SDK conversation", () => {
  it("passes no provider key, turns built-in tools off, and returns the reply and usage", async () => {
    vi.stubEnv("ANTHROPIC_API_KEY", "must-not-pass");
    const result = await converseWithClaudeAgentSdk(request());
    expect(result).toEqual({
      text: "Done.",
      turns: 1,
      usage: { input: 3, output: 5, cacheRead: 7, cacheWrite: 11 },
    });
    expect(state.prompt).toBe("Prompt.");
    expect(state.options).toMatchObject({ tools: [], settingSources: [], strictMcpConfig: true });
    expect(JSON.stringify(state.options?.env)).not.toContain("must-not-pass");
  });

  it("serves the given tools and reports a failed call to the model as an error", async () => {
    state.calls = [
      { name: "echo", arguments: { text: "hi" } },
      { name: "echo", arguments: { text: "bad" } },
      { name: "nope", arguments: {} },
    ];
    await converseWithClaudeAgentSdk(
      request({
        tools: [
          {
            name: "echo",
            description: "Echo",
            inputSchema: { type: "object" },
            async execute(_id, input) {
              const { text } = input as { text: string };
              if (text === "bad") throw new Error("refused");
              return [{ type: "text", text }];
            },
          },
        ],
      }),
    );
    expect(state.tools?.map((tool) => tool.name)).toEqual(["echo"]);
    expect(state.results.map((r) => [r.isError ?? false, r.content[0]?.text])).toEqual([
      [false, "hi"],
      [true, "refused"],
      [true, "No such tool: nope"],
    ]);
  });

  it.each([
    { apiKeySource: "ANTHROPIC_API_KEY", subscriptionType: "max" },
    { apiKeySource: "none" },
  ])("sends nothing without a Claude plan sign-in: %o", async (account) => {
    state.account = account as Record<string, string>;
    await expect(converseWithClaudeAgentSdk(request())).rejects.toThrow(ClaudePlanRequiredError);
    expect(state.prompt).toBeUndefined();
  });
});

describe("DocsFab under the Claude Agent SDK engine", () => {
  const options = async () => ({
    skillCrateDirectory,
    qualityDirectory,
    styleContext: await boundStyleContext(),
    model: validModelConfig,
  });

  it("selects the step worker by engine", async () => {
    const pi = createStepHarness(await options(), "pi");
    expect(pi).toBeInstanceOf(PiHarness);
    expect(pi).not.toBeInstanceOf(ClaudeAgentSdkHarness);
    expect(createStepHarness(await options(), "claude-agent-sdk")).toBeInstanceOf(
      ClaudeAgentSdkHarness,
    );
  });

  it("runs a step with DocsFab's own prompt, skill, and confined tools", async () => {
    const repositoryPath = await createRepository();
    await writeFile(resolve(repositoryPath, "guide.md"), "GUIDE-BODY-MARKER\n");
    state.calls = [
      { name: "read", arguments: { path: "guide.md" } },
      { name: "read", arguments: { path: "../outside.md" } },
    ];
    state.reply = "Review complete.";
    const harness = createStepHarness(await options(), "claude-agent-sdk");
    const result = await harness.runStep({ ...stepInput(repositoryPath), inferenceAttempt: 1 });
    expect(state.prompt).toMatch(/^<skill name="/u);
    expect(state.results[0]?.content[0]?.text).toContain("GUIDE-BODY-MARKER");
    expect(state.results[1]?.isError).toBe(true);
    expect(result.summary).toBe("Review complete.");
    expect(result.tools).toMatchObject({ totalCalls: 2, failedCalls: 1 });
    expect(result.usage).toMatchObject({ input: 3, output: 5, total: 26, turns: 3 });
  });

  it("answers one-shot model calls through the engine and opens no provider session", async () => {
    vi.stubEnv(CONVERSATION_ENGINE_ENVIRONMENT_VARIABLE, "claude-agent-sdk");
    state.reply = "One shot.";
    const connection = await createModelConnection(validModelConfig);
    const reply = await connection.runtime.completeSimple(connection.model, {
      systemPrompt: "S",
      messages: [{ role: "user", content: "Q", timestamp: 0 }],
    });
    expect(reply.content).toEqual([{ type: "text", text: "One shot." }]);
    expect(state.prompt).toBe("Q");
    expect(() =>
      connection.runtime.streamSimple(connection.model, { messages: [] }),
    ).toThrow(/opens no provider session/u);
  });
});
