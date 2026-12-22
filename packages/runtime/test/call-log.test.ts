// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { CALL_LOG_ENVIRONMENT_VARIABLE, withCallLog } from "../src/harness/call-log.js";
import { createConfinedToolSet } from "../src/harness/confined-tools.js";
import { temporaryRoots } from "./helpers/temp.js";

const temporaryDirectories = temporaryRoots();
const step = { runId: "run-1", workflow: "create-documentation", stepId: "plan-documentation" };

async function fixture() {
  const root = await temporaryDirectories.create("docsfab-call-log-");
  const workspace = join(root, "workspace");
  await mkdir(workspace);
  await writeFile(
    join(workspace, "a.txt"),
    Array.from({ length: 10 }, (_, index) => `line ${index + 1}\n`).join(""),
  );
  const toolSet = await createConfinedToolSet({ workspacePath: workspace, allowWrite: false });
  return { log: join(root, "calls.jsonl"), definitions: toolSet.definitions };
}

type Definitions = Awaited<ReturnType<typeof fixture>>["definitions"];

function read(definitions: Definitions, parameters: Record<string, unknown>) {
  const tool = definitions.find((definition) => definition.name === "read");
  if (!tool) throw new Error("Missing read tool");
  return tool.execute("call-1", parameters, undefined, undefined, undefined as never);
}

async function lines(path: string) {
  return (await readFile(path, "utf8"))
    .trimEnd()
    .split("\n")
    .map((line) => JSON.parse(line));
}

describe("operator call log", () => {
  it("leaves the definitions alone when no log is configured", async () => {
    const { definitions } = await fixture();
    expect(withCallLog(definitions, step, {})).toBe(definitions);
  });

  it("records the step, the arguments, and the delivered text without changing the result", async () => {
    const { log, definitions } = await fixture();
    const logged = withCallLog(definitions, step, { [CALL_LOG_ENVIRONMENT_VARIABLE]: log });
    const parameters = { path: "a.txt", offset: 3, limit: 2 };
    const plain = await read(definitions, parameters);
    const result = await read(logged, parameters);
    expect(result).toEqual(plain);
    const [entry, ...rest] = await lines(log);
    expect(rest).toEqual([]);
    expect(entry).toMatchObject({ ...step, tool: "read", ok: true, arguments: parameters });
    expect(entry.text).toContain("line 3\nline 4");
    expect(entry.bytes).toBe(Buffer.byteLength(entry.text));
  });

  it("records a failed call and still throws its error", async () => {
    const { log, definitions } = await fixture();
    const logged = withCallLog(definitions, step, { [CALL_LOG_ENVIRONMENT_VARIABLE]: log });
    await expect(read(logged, { path: "missing.txt" })).rejects.toThrow();
    expect((await lines(log))[0]).toMatchObject({ tool: "read", ok: false });
  });

  it("keeps the call working when the log cannot be written", async () => {
    const { log, definitions } = await fixture();
    const logged = withCallLog(definitions, step, {
      [CALL_LOG_ENVIRONMENT_VARIABLE]: join(log, "no", "such", "folder"),
    });
    await expect(read(logged, { path: "a.txt" })).resolves.toBeDefined();
  });

  it("refuses a relative log path", async () => {
    const { definitions } = await fixture();
    expect(() =>
      withCallLog(definitions, step, { [CALL_LOG_ENVIRONMENT_VARIABLE]: "calls.jsonl" }),
    ).toThrow(/absolute path/u);
  });
});
