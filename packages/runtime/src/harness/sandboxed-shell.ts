// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Fork addition, off unless `DOCSFAB_HANDS` names the folder that holds the
 * sandbox (`run.sh`, `run.sb`, `hands-server.mjs`). A checking step then gets
 * `bash` in a box of its own: a copy of the workspace, no network, writes only
 * inside the copy, and nothing carried back. DocsFab's workspace stays
 * read-only to the step. Boxes are kept under `DOCSFAB_BOX_DIR` as evidence.
 */
import { type ChildProcess, spawn } from "node:child_process";
import { access, cp, mkdir, mkdtemp, realpath, rm } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import { dirname, isAbsolute, join, relative } from "node:path";
import { createInterface } from "node:readline";

import type { ConversationTool } from "../conversation-engine/claude-agent-sdk.js";

export const HANDS_ENVIRONMENT_VARIABLE = "DOCSFAB_HANDS";
export const BOX_DIRECTORY_ENVIRONMENT_VARIABLE = "DOCSFAB_BOX_DIR";

const START_TIMEOUT_MS = 60_000;
const STOP_TIMEOUT_MS = 5_000;
const LEFT_OUT = new Set([".git", ".docsfab"]);
const SYSTEM_NODE = ["/opt/homebrew/", "/usr/", "/Library/"];

const SHELL_STEPS = new Set([
  "provisional-technical-verification",
  "verify-technical-accuracy",
  "provisional-revised-technical-verification",
  "verify-revised-technical-accuracy",
]);

export const SHELL_NOTE = [
  "Command execution is authorized for this step. mcp__docsfab__bash runs commands in a private copy of the repository that includes the candidate documentation. It has no network, and nothing you change there reaches the repository or the documentation.",
  "Check the documentation by running the software, not only by reading. Build it the way the documentation says to. Run the commands and examples the documentation shows, and write small tests of the behavior it claims: results, defaults, error messages, and edge cases.",
  "Where the software contradicts the documentation, report the claim as conflicting, cite the source lines that explain it, and state what you ran and what it printed. If a command cannot run in the box, say so; that is a limit of the box, not a defect in the documentation.",
].join("\n");

const BASH_DESCRIPTION =
  "Run a bash command in a private copy of the repository. The working folder and exported variables carry over between calls. The default timeout is 2 minutes, at most 10. Output over 30,000 bytes per stream is cut in the middle.";

const BASH_SCHEMA = {
  type: "object",
  properties: {
    command: { type: "string", description: "The command to run." },
    timeout: { type: "number", description: "Optional timeout in milliseconds, at most 600000." },
  },
  required: ["command"],
};

export interface SandboxedShell {
  readonly tool: ConversationTool;
  readonly box: string;
  close(): Promise<void>;
}

export function shellConfigured(
  stepId: string,
  environment: NodeJS.ProcessEnv = process.env,
): boolean {
  return SHELL_STEPS.has(stepId) && Boolean(environment[HANDS_ENVIRONMENT_VARIABLE]?.trim());
}

function absolute(environment: NodeJS.ProcessEnv, name: string): string {
  const value = environment[name]?.trim() ?? "";
  if (!isAbsolute(value)) throw new Error(`${name} must be an absolute path.`);
  return value;
}

/** The box's one way out: it says hello, asks before each call, and hands back each result. */
async function listen(socket: string): Promise<Server> {
  const server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => chunks.push(chunk));
    request.on("end", () => {
      let answer: unknown;
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
        if (request.url === "/h/v1/hello") {
          answer = {
            instructions: "",
            tools: [
              {
                name: "bash",
                description: BASH_DESCRIPTION,
                inputSchema: BASH_SCHEMA,
                runs: "box",
              },
            ],
          };
        } else if (request.url === "/h/v1/ask") {
          answer =
            body.tool === "bash" && typeof body.input?.command === "string"
              ? {
                  answer: "yes",
                  input: { command: body.input.command, timeout: body.input.timeout },
                }
              : { answer: "no", reason: "Only bash with a command is offered here." };
        } else if (request.url === "/h/v1/result") {
          answer = {};
        }
      } catch {
        // Not JSON: refused below.
      }
      const data = JSON.stringify(answer ?? {});
      response.writeHead(answer === undefined ? 400 : 200, { "content-type": "application/json" });
      response.end(data);
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(socket, () => resolve());
  });
  return server;
}

/** JSON-RPC over the boxed server's stdio. */
function speakTo(child: ChildProcess) {
  const waiting = new Map<number, { done(value: any): void; fail(error: Error): void }>();
  let sequence = 0;
  let stderr = "";
  let ended: Error | undefined;
  const end = (reason: string) => {
    ended ??= new Error(`The sandboxed shell ${reason}. ${stderr.trim()}`.trim());
    for (const call of waiting.values()) call.fail(ended);
    waiting.clear();
  };
  child.stderr!.on("data", (chunk: Buffer) => {
    stderr = (stderr + chunk.toString("utf8")).slice(-2000);
  });
  child.stdin!.on("error", () => end("closed its input"));
  child.on("error", (error) => end(`did not start: ${error.message}`));
  child.on("close", (code) => end(`ended (exit ${code ?? "by signal"})`));
  createInterface({ input: child.stdout! }).on("line", (line) => {
    try {
      const message = JSON.parse(line);
      const call = waiting.get(message.id);
      if (!call) return;
      waiting.delete(message.id);
      if (message.error) call.fail(new Error(String(message.error.message)));
      else call.done(message.result);
    } catch {
      // Not a message.
    }
  });
  return (method: string, params: unknown, timeoutMs?: number) =>
    new Promise<any>((resolve, reject) => {
      if (ended) return reject(ended);
      const id = ++sequence;
      const timer = timeoutMs
        ? setTimeout(() => {
            waiting.delete(id);
            reject(new Error(`The sandboxed shell did not answer ${method}. ${stderr.trim()}`.trim()));
          }, timeoutMs)
        : undefined;
      waiting.set(id, {
        done: (value) => {
          clearTimeout(timer);
          resolve(value);
        },
        fail: (error) => {
          clearTimeout(timer);
          reject(error);
        },
      });
      child.stdin!.write(`${JSON.stringify({ jsonrpc: "2.0", id, method, params })}\n`);
    });
}

export async function openSandboxedShell(
  workspace: string,
  stepId: string,
  environment: NodeJS.ProcessEnv = process.env,
): Promise<SandboxedShell> {
  const hands = await realpath(absolute(environment, HANDS_ENVIRONMENT_VARIABLE));
  for (const name of ["run.sh", "run.sb", "hands-server.mjs"]) await access(join(hands, name));
  const root = dirname(hands);
  const boxes = absolute(environment, BOX_DIRECTORY_ENVIRONMENT_VARIABLE);
  await mkdir(boxes, { recursive: true, mode: 0o700 });
  const box = await mkdtemp(join(await realpath(boxes), `${stepId}-`));
  const [work, temporary, home] = ["work", "tmp", "home"].map((name) => join(box, name)) as [
    string,
    string,
    string,
  ];
  await mkdir(temporary);
  await mkdir(home);
  await cp(workspace, work, {
    recursive: true,
    verbatimSymlinks: true,
    filter: (source) => !LEFT_OUT.has(relative(workspace, source)),
  });

  // Beside the hands, because a Unix socket path must fit in 104 bytes.
  const socketDirectory = await mkdtemp(join(root, ".sock-"));
  const socket = join(socketDirectory, "h");
  let server: Server | undefined;
  let child: ChildProcess | undefined;
  const close = async () => {
    const running = child;
    if (running && running.exitCode === null && running.signalCode === null) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => running.kill("SIGKILL"), STOP_TIMEOUT_MS);
        running.once("close", () => {
          clearTimeout(timer);
          resolve();
        });
        running.stdin?.end();
      });
    }
    server?.closeAllConnections();
    await new Promise<void>((resolve) => (server ? server.close(() => resolve()) : resolve()));
    await rm(socketDirectory, { recursive: true, force: true });
  };
  try {
    server = await listen(socket);
    const node = await realpath(process.execPath);
    const nodeRead = SYSTEM_NODE.some((prefix) => node.startsWith(prefix))
      ? []
      : ["--read", dirname(dirname(node))];
    child = spawn(
      "/usr/bin/env",
      [
        "-i",
        `HOME=${environment.HOME ?? ""}`,
        "LANG=en_US.UTF-8",
        "PATH=/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "TF_SERVER=hands",
        `TF_SOCKET=${socket}`,
        "/bin/bash",
        join(hands, "run.sh"),
        ...["--root", root, "--profile", "strict", "--tmp", temporary, "--box-home", home],
        ...["--cwd", work, "--socket", socket, "--read", hands],
        ...nodeRead,
        box,
        "--",
        node,
        join(hands, "hands-server.mjs"),
      ],
      { stdio: ["pipe", "pipe", "pipe"], cwd: box },
    );
    const ask = speakTo(child);
    await ask("initialize", { protocolVersion: "2025-06-18" }, START_TIMEOUT_MS);
    return {
      box,
      close,
      tool: {
        name: "bash",
        description: BASH_DESCRIPTION,
        inputSchema: BASH_SCHEMA,
        async execute(_callId, input) {
          const result = await ask("tools/call", { name: "bash", arguments: input });
          // A command that fails is an answer, not a broken tool: its exit code leads the text.
          return Array.isArray(result?.content) ? result.content : [];
        },
      },
    };
  } catch (error) {
    await close();
    throw error;
  }
}
