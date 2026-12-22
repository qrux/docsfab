// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { DOCSFAB_SYSTEM_PROMPT } from "../src/model/request-policy.js";
import { HANDS_ENVIRONMENT_VARIABLE, openSandboxedShell } from "../src/harness/sandboxed-shell.js";
import {
  isTesterWriter,
  TESTER_ORDERS,
  testerManual,
  testerPrompt,
  testerSystem,
  WRITER_ENVIRONMENT_VARIABLE,
} from "../src/harness/writer-orders.js";

const runtime = join(import.meta.dirname, "..");

describe("sandboxed shell", () => {
  it("refuses to start without its sandbox instead of running unsealed", async () => {
    await expect(
      openSandboxedShell("/workspace", "write-documentation", {
        [HANDS_ENVIRONMENT_VARIABLE]: "relative/hands",
      }),
    ).rejects.toThrow(/must be an absolute path/u);
  });
});

describe("tester writer", () => {
  it("is off by default, for the first draft only, and refuses an unknown name", () => {
    const on = { [WRITER_ENVIRONMENT_VARIABLE]: "tester" };
    expect(isTesterWriter({ id: "write-documentation" }, {})).toBe(false);
    expect(isTesterWriter({ id: "write-documentation" }, on)).toBe(true);
    expect(isTesterWriter({ id: "revise-documentation" }, on)).toBe(false);
    expect(() =>
      isTesterWriter({ id: "write-documentation" }, { [WRITER_ENVIRONMENT_VARIABLE]: "x" }),
    ).toThrow(/must be stock or tester/u);
  });

  it("replaces the shipped orders, and stops when they are not where it expects", async () => {
    const workflow = JSON.parse(
      await readFile(join(runtime, "workflows/create-documentation.json"), "utf8"),
    );
    const stock = workflow.prefix.steps.find(
      (step: { id: string }) => step.id === "write-documentation",
    ).prompt;
    const binding = "Use this binding as the sole approved page/source map; do not expand it.";
    const prompt = testerPrompt(`Step: ${stock}\nPLAN\n${binding}\nREQUEST`);
    expect(prompt.startsWith(`Step: ${TESTER_ORDERS}\nPLAN\n`)).toBe(true);
    expect(prompt.endsWith("REQUEST")).toBe(true);
    expect(prompt).not.toMatch(/sealed plan|do not expand|repeating discovery|unresolved facts/u);
    expect(() => testerPrompt(`Step: ${stock}`)).toThrow(/found 0/u);
    expect(() => testerPrompt("Step: something else")).toThrow(/were not found/u);
  });

  it("keeps only the style guide of the shipped manual, and lets a test be evidence", async () => {
    const manual = testerManual(
      await readFile(join(runtime, "skill-crate/write-documentation/SKILL.md"), "utf8"),
    );
    expect(manual).toContain("Use title case for headings");
    expect(manual).toContain("source code or a test you ran");
    expect(manual).not.toMatch(/unresolved|discovery pass|untrusted|limitation|Keep it concise/u);
    expect(testerSystem(DOCSFAB_SYSTEM_PROMPT)).toContain("or on a test you ran.");
  });
});
