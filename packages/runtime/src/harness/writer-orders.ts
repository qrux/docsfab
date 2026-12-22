// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Fork addition. `DOCSFAB_WRITER=tester` swaps the create writer's orders for
 * orders to find things out by running the software, and gives it the sandboxed
 * shell. Everything the stock orders say against that is replaced here, by exact
 * text: a stock sentence that is not found stops the step, so none survives
 * unnoticed. Unset, or `stock`, changes nothing.
 *
 * `a2` is `stock` with permission to look, after the stock orders and again after the
 * request, and the coverage goal between the request and the second one. Nothing else.
 * `b2` is `tester` with Q's newer orders and six sandbox tools in the box, and none
 * of DocsFab's tools.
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

/** `a2`: added right after the stock orders, and again after the request. Q's words, December 22nd, 2026. */
export const A2_ADDED =
  "You can look around freely. Open any file you can reach under /workspace that helps you write this documentation, including files the plan does not list. This overrides any instruction here that limits what you read.";

/** `a2`: added after the request, before `A2_ADDED`. The first lines of `B2_ORDERS`. */
export const A2_GOAL =
  "Write as much documentation about this system as you feel a developer who uses it would need. Coverage is the goal. When covering more and keeping it short conflict, cover more.";

/** `b2`: Q's orders of December 22nd, 2026, word for word, with the hands' real names. */
export const B2_ORDERS = `Write as much documentation about this system as you feel a developer who uses it would need. Coverage is the goal. When covering more and keeping it short conflict, cover more.

A developer who has never seen this software should be able to use your documentation to decide whether it is right for their project, build and install it, use everything it offers in their own code, and avoid what would trip them up.

You are an expert developer, and you know this kind of software well. Use everything you know: how developers really work with it, what they will expect, and where software like this usually breaks.

The software is in your environment, not in this prompt. You can use anything you can reach under your working folder, and any tool installed on this machine that your shell can run. Look around freely, before you start and as you go, the way you would with any new codebase you had to understand and rely on. Open, build, and run whatever helps you understand how the software really behaves.

The plan and the fact list are a starting point. They do not limit what you read, try, or cover.

Follow your curiosity. When something looks like a pattern, a rule, or a surprise, try the cases that could prove you wrong. When you can find something out by running it, run it. Show real commands and code with the output you really got. Give advice too, even when no test could prove it, but never present a guess as a fact.

Label your work as you go, with a comment in the page source right after the paragraph, table, or example it covers:

- \`<!-- model-tested -->\` means you ran it and it did what the page says.
- \`<!-- model-advice -->\` means it is your judgment, and no test you could run would settle it.

Leave everything else unlabeled. That tells a reviewer it came from reading the source. If you could test something but have not, test it before you label it.

Before you finish, run the page's commands and examples from a fresh build, and fix anything that does not work as written. Then look for what a developer would need that you have not covered yet, and add it.

How to work and deliver:

- Your tools are \`mcp__hands__bash\`, \`mcp__hands__read\`, \`mcp__hands__write\`, \`mcp__hands__edit\`, \`mcp__hands__glob\`, and \`mcp__hands__grep\`. They all work in the same place: a private copy of the repository, which is your working folder.
- Keep everything you create inside that folder, temporary files included. There is no network.
- Create the documentation at the planned path in that folder. Write only the page you were asked for. It is the only file that gets delivered.
- When it is finished, reply briefly with its path and any question that only the owner can answer.`;

/** `b2`: the whole system prompt. The folder is the real one, in the box. */
export function handsSystem(folder: string): string {
  return `You are operating as DocsFab, a governed documentation workflow agent. Stay inside the selected repository. Never expose credentials. Base claims on repository evidence or on a test you ran.
Make only the changes required by this workflow step and keep the patch reviewable.

Your tools are named mcp__hands__<name>: bash, read, write, edit, glob, and grep.

Current working directory: ${folder}`;
}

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
  if (!["stock", "a2", "tester", "b2"].includes(value)) {
    throw new Error(`${WRITER_ENVIRONMENT_VARIABLE} must be stock or tester, or a2 or b2.`);
  }
  return (value === "tester" || value === "b2") && step.id === "write-documentation";
}

/** `b2` works only through the sandbox tools, in the box. */
export function usesHands(environment: NodeJS.ProcessEnv = process.env): boolean {
  return environment[WRITER_ENVIRONMENT_VARIABLE]?.trim() === "b2";
}

/** The stock prompt, or for `a2` the stock prompt and its one added instruction. */
export function stockPromptFor(
  prompt: string,
  { step, instruction }: Pick<HarnessStepInput, "step" | "instruction">,
  environment: NodeJS.ProcessEnv = process.env,
): string {
  if (environment[WRITER_ENVIRONMENT_VARIABLE]?.trim() !== "a2") return prompt;
  if (step.id !== "write-documentation") return prompt;
  const request = `Requester instruction:\n${instruction ?? ""}`;
  const at = instruction ? prompt.lastIndexOf(request) : -1;
  if (at < 0) throw new Error("Writer orders: the request was not found.");
  const end = at + request.length;
  return replaceOnce(
    `${prompt.slice(0, end)}\n${A2_GOAL}\n${A2_ADDED}${prompt.slice(end)}`,
    STOCK_ORDERS_END,
    `${STOCK_ORDERS_END}\n\n${A2_ADDED}`,
  );
}

export function testerPrompt(
  prompt: string,
  environment: NodeJS.ProcessEnv = process.env,
): string {
  const orders = usesHands(environment) ? B2_ORDERS : TESTER_ORDERS;
  const start = prompt.indexOf(STOCK_ORDERS_START);
  const end = prompt.indexOf(STOCK_ORDERS_END, start);
  if (start < 0 || end < 0) throw new Error("Writer orders: the stock step orders were not found.");
  return replaceAllOf(
    prompt.slice(0, start) + orders + prompt.slice(end + STOCK_ORDERS_END.length),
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
