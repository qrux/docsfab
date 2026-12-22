// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Fork addition. `DOCSFAB_WRITER=tester` swaps the create writer's orders for
 * orders to find things out by running the software, and gives it the sandboxed
 * shell. Everything the stock orders say against that is replaced here, by exact
 * text: a stock sentence that is not found stops the step, so none survives
 * unnoticed. Unset, or `stock`, changes nothing.
 */
import type { HarnessStepInput } from "../execution/contracts.js";

export const WRITER_ENVIRONMENT_VARIABLE = "DOCSFAB_WRITER";
export const MODEL_TESTED_FILE = "model-tested.json";

export const TESTER_ORDERS = `You have the full source and a box where you can build and run anything. Your job is to find out how this software really behaves, then write the guide a user needs.

Bring everything you know: SQLite, Postgres, C, JSON, and any other tools typically used in dev workflows with these tools, how people really use them, and where software like this usually breaks. What you know tells you what to try.

If the environment has the tools, go ahead and use them to answer questions, by creating a test to prove each answer if you can. Label those answers "model-tested".

Build it. Use it. Cover everything a user can call or configure.

Follow your curiosity. When something looks like a pattern, a rule or a surprise, test it, including with cases that could prove you wrong.

Write what you found, with real commands and real output. If you can test a question, never leave it for the reader. The plan and fact list are only a starting point.

If you can't prove something either way, leave it out and don't mention it. Ask the owner a question only if the guide needs an answer that no test could give.

Write only the page you were asked for.

How your tools work:

- \`mcp__docsfab__bash\` runs in the box, a private copy of the repository. It starts in the copy's top folder, so do not \`cd /workspace\`. It has no network. Nothing you do there reaches the repository or the guide.
- \`mcp__docsfab__write\` and \`mcp__docsfab__edit\` make the guide itself, at the planned path in the repository.
- The label "model-tested" goes in a file, not on the page. In the box's top folder, keep \`${MODEL_TESTED_FILE}\`: a JSON array with one entry for each answer on the page that you got or proved by a test. Each entry is {"claim": the sentence as it reads on the page, "test": the bash commands that prove it, "output": what they printed, "source": "file:line" if the source also says it, else null}. Each test must work by itself from the top folder of a clean copy that has already been built the way the guide says.`;

const STOCK_ORDERS_START = "Use the locked write-documentation catalog skill in create mode.";
const STOCK_ORDERS_END = "independent reviewers must establish their own conclusions.";

const PROMPT_CHANGES: readonly (readonly [string, string])[] = [
  [
    "Use this binding as the sole approved page/source map; do not expand it.",
    "Write only the page this plan names. The plan does not limit what you read, run, or cover.",
  ],
];
const SYSTEM_CHANGES: readonly (readonly [string, string])[] = [
  [
    "Base claims on repository evidence.",
    "Base claims on repository evidence or on a test you ran.",
  ],
];
const STYLE_CHANGES: readonly (readonly [string, string])[] = [
  ["source code or another checked-in source of truth", "source code or a test you ran"],
];

/** Matches across the line wraps of the stock text. */
function replaceOnce(text: string, stock: string, replacement: string): string {
  const pattern = stock
    .split(/\s+/)
    .map((word) => word.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&"))
    .join("\\s+");
  const found = text.match(new RegExp(pattern, "gu"))?.length ?? 0;
  if (found !== 1) {
    throw new Error(`Writer orders: expected the stock text once, found ${found}: ${stock}`);
  }
  return text.replace(new RegExp(pattern, "u"), () => replacement);
}

function replaceAllOf(text: string, changes: readonly (readonly [string, string])[]): string {
  return changes.reduce((result, [stock, mine]) => replaceOnce(result, stock, mine), text);
}

export function isTesterWriter(
  step: Pick<HarnessStepInput["step"], "id">,
  environment: NodeJS.ProcessEnv = process.env,
): boolean {
  const value = environment[WRITER_ENVIRONMENT_VARIABLE]?.trim() || "stock";
  if (value !== "stock" && value !== "tester") {
    throw new Error(`${WRITER_ENVIRONMENT_VARIABLE} must be stock or tester.`);
  }
  return value === "tester" && step.id === "write-documentation";
}

export function testerPrompt(prompt: string): string {
  const start = prompt.indexOf(STOCK_ORDERS_START);
  const end = prompt.indexOf(STOCK_ORDERS_END, start);
  if (start < 0 || end < 0) throw new Error("Writer orders: the stock step orders were not found.");
  return replaceAllOf(
    prompt.slice(0, start) + TESTER_ORDERS + prompt.slice(end + STOCK_ORDERS_END.length),
    PROMPT_CHANGES,
  );
}

export function testerSystem(system: string): string {
  return replaceAllOf(system, SYSTEM_CHANGES);
}

/** Of the stock writing manual, only its style guide. */
export function testerManual(manual: string): string {
  const start = manual.indexOf("## Style guide");
  const end = manual.indexOf("## Authoring step");
  if (start < 0 || end < start) throw new Error("Writer orders: the style guide was not found.");
  return `# Write Documentation\n\n${replaceAllOf(manual.slice(start, end), STYLE_CHANGES)}`;
}
