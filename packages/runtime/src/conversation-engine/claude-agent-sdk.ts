// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * One conversation through the Claude Agent SDK on the operator's Claude plan.
 *
 * The SDK is not a dependency of this package: `DOCSFAB_AGENT_SDK` names its
 * `sdk.mjs`, else it is resolved by name. The child process gets a short
 * environment with no provider key in it, and the prompt is released only after
 * the SDK reports a Claude plan and no API key. Claude Code's own tools are off;
 * the model has only the tools passed in, which run in this process.
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { isAbsolute, join } from "node:path";
import { pathToFileURL } from "node:url";

import { guardPrompt } from "./prompt-guard.js";

export const AGENT_SDK_ENVIRONMENT_VARIABLE = "DOCSFAB_AGENT_SDK";
const DEFAULT_SERVER = "docsfab";
const PASSED_ENVIRONMENT = [
  "HOME",
  "USER",
  "LOGNAME",
  "SHELL",
  "LANG",
  "LC_ALL",
  "TMPDIR",
  "TERM",
] as const;

export interface ConversationTool {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: unknown;
  /** Resolves to MCP content blocks; a rejection reaches the model as an error result. */
  execute(callId: string, input: unknown): Promise<readonly unknown[]>;
}

export interface ConversationRequest {
  readonly system: string;
  readonly prompt: string;
  readonly model: string;
  readonly tools: readonly ConversationTool[];
  /** The tools are named `mcp__<server>__<name>`; `docsfab` unless given. */
  readonly server?: string | undefined;
  /** Names the saved prompt: the step's id. */
  readonly label?: string | undefined;
  /** The page being written, which a later step's prompt may quote. */
  readonly page?: string | undefined;
  readonly thinking: boolean;
  readonly effort?: string | undefined;
  readonly maxTurns: number;
  readonly maxOutputTokens: number;
  readonly timeoutMs: number;
  readonly signal?: AbortSignal | undefined;
  readonly onTurn?: (() => void) | undefined;
}

export interface ConversationResult {
  /** The final settled reply. */
  readonly text: string;
  readonly turns: number;
  readonly usage: {
    readonly input: number;
    readonly output: number;
    readonly cacheRead: number;
    readonly cacheWrite: number;
  };
}

/** The account is not a Claude plan, so nothing was sent to a model. */
export class ClaudePlanRequiredError extends Error {
  public constructor() {
    super(
      "The claude-agent-sdk engine needs a Claude plan sign-in and refuses an API key; nothing was sent to a model.",
    );
    this.name = "ClaudePlanRequiredError";
  }
}

interface AgentSdkAccount {
  readonly subscriptionType?: string;
  readonly apiKeySource?: string;
}

interface AgentSdkMessage {
  readonly type: string;
  readonly subtype?: string;
  readonly is_error?: boolean;
  readonly result?: string;
  readonly errors?: readonly string[];
  readonly num_turns?: number;
  readonly parent_tool_use_id?: string | null;
  readonly usage?: Readonly<Record<string, unknown>>;
}

interface AgentSdkQuery extends AsyncIterable<AgentSdkMessage> {
  accountInfo(): Promise<AgentSdkAccount>;
  close(): void;
}

interface AgentSdk {
  query(input: { prompt: AsyncIterable<unknown>; options: Record<string, unknown> }): AgentSdkQuery;
}

interface McpTransport {
  onmessage?: (message: McpMessage) => void;
  start(): Promise<void>;
  send(message: unknown): Promise<void>;
}

interface McpMessage {
  readonly id?: string | number;
  readonly method?: string;
  readonly params?: Readonly<Record<string, unknown>>;
}

async function loadAgentSdk(environment: NodeJS.ProcessEnv): Promise<AgentSdk> {
  const path = environment[AGENT_SDK_ENVIRONMENT_VARIABLE]?.trim();
  if (path && !isAbsolute(path)) {
    throw new Error(`${AGENT_SDK_ENVIRONMENT_VARIABLE} must be an absolute path to sdk.mjs.`);
  }
  const specifier: string = path ? pathToFileURL(path).href : "@anthropic-ai/claude-agent-sdk";
  return (await import(specifier)) as AgentSdk;
}

/**
 * The tools as an in-process MCP server. The SDK only calls `connect`, so the
 * four methods it speaks are answered here and no MCP package is needed.
 */
function toolServer(tools: readonly ConversationTool[], SERVER: string) {
  const byName = new Map(tools.map((tool) => [tool.name, tool]));
  let sequence = 0;
  const call = async (params: McpMessage["params"]) => {
    const name = String(params?.name ?? "");
    const tool = byName.get(name);
    if (!tool) return { content: [{ type: "text", text: `No such tool: ${name}` }], isError: true };
    const meta = params?._meta as Record<string, unknown> | undefined;
    const callId = meta?.["claudecode/toolUseId"];
    sequence += 1;
    try {
      const content = await tool.execute(
        typeof callId === "string" && callId ? callId : `${SERVER}-${sequence}`,
        params?.arguments ?? {},
      );
      return { content };
    } catch (error) {
      const text = error instanceof Error ? error.message : String(error);
      return { content: [{ type: "text", text }], isError: true };
    }
  };
  const answer = async (message: McpMessage): Promise<unknown> => {
    switch (message.method) {
      case "initialize":
        return {
          protocolVersion: message.params?.protocolVersion ?? "2025-06-18",
          capabilities: { tools: {} },
          serverInfo: { name: SERVER, version: "1" },
        };
      case "ping":
        return {};
      case "tools/list":
        return {
          tools: tools.map(({ name, description, inputSchema }) => ({
            name,
            description,
            inputSchema,
            // Load every tool from the first turn, and hand long results over whole:
            // DocsFab already caps each one.
            _meta: { "anthropic/alwaysLoad": true, "anthropic/maxResultSizeChars": 500_000 },
          })),
        };
      case "tools/call":
        return call(message.params);
      default:
        return undefined;
    }
  };
  return {
    async connect(transport: McpTransport) {
      transport.onmessage = (message) => {
        if (message.id === undefined || message.method === undefined) return;
        void answer(message).then((result) =>
          transport.send(
            result === undefined
              ? {
                  jsonrpc: "2.0",
                  id: message.id,
                  error: { code: -32601, message: `Method not found: ${message.method}` },
                }
              : { jsonrpc: "2.0", id: message.id, result },
          ),
        );
      };
      await transport.start();
    },
    async close() {
      // Nothing outlives the conversation.
    },
  };
}

function count(usage: AgentSdkMessage["usage"], name: string): number {
  const value = usage?.[name];
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : 0;
}

export async function converseWithClaudeAgentSdk(
  request: ConversationRequest,
  environment: NodeJS.ProcessEnv = process.env,
): Promise<ConversationResult> {
  const SERVER = request.server ?? DEFAULT_SERVER;
  await guardPrompt({ ...request, label: request.label ?? "one-shot" }, environment);
  const sdk = await loadAgentSdk(environment);
  const child: Record<string, string> = {
    PATH: "/usr/bin:/bin:/usr/sbin:/sbin",
    CLAUDE_CODE_DISABLE_AUTO_MEMORY: "1",
    // A conversation too long for the window must fail, never be summarized behind DocsFab's back.
    DISABLE_AUTO_COMPACT: "1",
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
    CLAUDE_CODE_MAX_OUTPUT_TOKENS: String(request.maxOutputTokens),
    MAX_MCP_OUTPUT_TOKENS: "200000",
  };
  for (const name of PASSED_ENVIRONMENT) {
    const value = environment[name];
    if (value) child[name] = value;
  }
  // An empty folder: the model is told nothing about the real checkout.
  const cwd = await mkdtemp(join(tmpdir(), "docsfab-engine-"));
  let release: (value: boolean) => void = () => undefined;
  const released = new Promise<boolean>((resolve) => {
    release = resolve;
  });
  let finish: () => void = () => undefined;
  const finished = new Promise<void>((resolve) => {
    finish = resolve;
  });
  async function* messages() {
    if (!(await released)) return;
    yield {
      type: "user",
      message: { role: "user", content: request.prompt },
      parent_tool_use_id: null,
      session_id: "",
    };
    // The input stays open until the result, so in-process tools can answer.
    await finished;
  }
  const query = sdk.query({
    prompt: messages(),
    options: {
      model: request.model,
      cwd,
      env: child,
      systemPrompt: request.system,
      tools: [],
      mcpServers:
        request.tools.length > 0
          ? { [SERVER]: { type: "sdk", name: SERVER, instance: toolServer(request.tools, SERVER) } }
          : {},
      strictMcpConfig: true,
      allowedTools: request.tools.map((tool) => `mcp__${SERVER}__${tool.name}`),
      permissionMode: "dontAsk",
      settingSources: [],
      persistSession: false,
      maxTurns: request.maxTurns,
      ...(request.thinking
        ? { thinking: { type: "adaptive" }, effort: request.effort ?? "medium" }
        : { thinking: { type: "disabled" } }),
    },
  });
  let failure: Error | undefined;
  const stop = (error: Error) => {
    failure ??= error;
    release(false);
    finish();
    query.close();
  };
  const onAbort = () => stop(new Error("The conversation was cancelled."));
  if (request.signal?.aborted) onAbort();
  else request.signal?.addEventListener("abort", onAbort, { once: true });
  const watchdog = setTimeout(
    () => stop(new Error(`The conversation timed out after ${request.timeoutMs}ms.`)),
    request.timeoutMs,
  );
  void query.accountInfo().then(
    (account) => {
      const key = account.apiKeySource ?? "none";
      if (account.subscriptionType && (key === "none" || key === "oauth")) release(true);
      else stop(new ClaudePlanRequiredError());
    },
    (error: unknown) => stop(error instanceof Error ? error : new Error(String(error))),
  );
  let result: AgentSdkMessage | undefined;
  try {
    for await (const message of query) {
      if (message.type === "assistant" && !message.parent_tool_use_id) request.onTurn?.();
      if (message.type === "system" && message.subtype === "compact_boundary") {
        stop(new Error("The Claude Agent SDK compacted the conversation."));
      }
      if (message.type === "result") {
        result = message;
        finish();
      }
    }
  } catch (error) {
    failure ??= error instanceof Error ? error : new Error(String(error));
  } finally {
    clearTimeout(watchdog);
    request.signal?.removeEventListener("abort", onAbort);
    finish();
    await rm(cwd, { recursive: true, force: true });
  }
  if (failure) throw failure;
  if (!result) throw new Error("The Claude Agent SDK ended without a result.");
  if (result.is_error || result.subtype !== "success") {
    throw new Error(
      `The Claude Agent SDK stopped (${result.subtype ?? "error"}): ${
        result.result ?? result.errors?.join("; ") ?? "no reason given"
      }`,
    );
  }
  return {
    text: result.result ?? "",
    turns: result.num_turns ?? 0,
    usage: {
      input: count(result.usage, "input_tokens"),
      output: count(result.usage, "output_tokens"),
      cacheRead: count(result.usage, "cache_read_input_tokens"),
      cacheWrite: count(result.usage, "cache_creation_input_tokens"),
    },
  };
}
