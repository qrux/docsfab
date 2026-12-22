// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { createConfinedToolSet } from "../src/harness/confined-tools.js";
import { readWorkspaceFirst } from "../src/harness/read-first.js";
import { temporaryRoots } from "./helpers/temp.js";

const temporaryDirectories = temporaryRoots();

async function workspace(readTextRendering: "raw" | "source-coordinates" = "raw") {
  const root = await temporaryDirectories.create("docsfab-read-first-");
  const toolSet = await createConfinedToolSet({
    workspacePath: root,
    allowWrite: false,
    readTextRendering,
  });
  const tool = toolSet.definitions.find((definition) => definition.name === "read");
  if (!tool) throw new Error("Missing read tool");
  let calls = 0;
  return {
    root,
    calls: () => calls,
    read: async (parameters: { path: string; offset: number; limit: number }) => {
      calls += 1;
      const result = await tool.execute(
        `call-${calls}`,
        parameters,
        undefined,
        undefined,
        undefined as never,
      );
      return result.content.map((block) => ("text" in block ? block.text : "")).join("");
    },
  };
}

describe("read-first", () => {
  it("delivers a file far over the output cap whole, blank lines at page ends included", async () => {
    const { root, read, calls } = await workspace();
    const body = Array.from({ length: 9000 }, (_, index) =>
      index % 3 === 0 ? "" : `line ${index + 1} ${"x".repeat(20)}`,
    ).join("\n");
    await writeFile(join(root, "big.c"), `${body}\n`);
    const text = await readWorkspaceFirst(root, read);
    expect(text).toContain(`----- FILE: big.c -----\n${body}\n`);
    expect(calls()).toBeGreaterThan(5);
    expect(text).not.toContain("Not included");
  });

  it("walks folders, leaves out DocsFab's own files, and names what it did not read", async () => {
    const { root, read } = await workspace();
    await mkdir(join(root, "src"));
    await mkdir(join(root, ".docsfab"));
    await writeFile(join(root, "src", "a.c"), "int a;\n");
    await writeFile(join(root, ".docsfab", "task.json"), "HOST-FILE\n");
    await writeFile(join(root, "blob.bin"), Buffer.from([0, 1, 2]));
    const text = await readWorkspaceFirst(root, read);
    expect(text).toContain("----- FILE: src/a.c -----\nint a;\n");
    expect(text).not.toContain("HOST-FILE");
    expect(text).toContain("Not included: blob.bin");
  });

  it("keeps every line's number when the step's reads carry source lines", async () => {
    const { root, read } = await workspace("source-coordinates");
    const lines = Array.from({ length: 5000 }, (_, index) => (index % 4 === 0 ? "" : `x${index}`));
    await writeFile(join(root, "a.c"), `${lines.join("\n")}\n`);
    const text = await readWorkspaceFirst(root, read, true);
    const body = lines.map((line, index) => `${index + 1}\t${line}`).join("\n");
    expect(text).toContain(`----- FILE: a.c -----\n${body}\n`);
    expect(text).not.toContain("Not included");
  });
});
