// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Fork addition, off by default. When `DOCSFAB_CALL_LOG` names an absolute path,
 * every confined tool call appends one JSON line there: the step, the arguments,
 * and exactly the text the model received. The log holds repository text, so it
 * belongs on the operator's own disk. It observes only: a call's result or error
 * is the same with the log on, off, or unwritable.
 */
import { appendFileSync } from "node:fs";
import { isAbsolute } from "node:path";

export const CALL_LOG_ENVIRONMENT_VARIABLE = "DOCSFAB_CALL_LOG";

export interface CallLogStep {
  readonly runId?: string | undefined;
  readonly workflow: string;
  readonly stepId: string;
}

function deliveredText(result: unknown): string {
  const content = (result as { content?: unknown } | undefined)?.content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block: { type?: unknown; text?: unknown }) =>
      block?.type === "text" && typeof block.text === "string" ? block.text : "",
    )
    .join("");
}

/** Wrap definitions as the outermost layer, so the log records what the model saw. */
export function withCallLog<
  T extends { readonly name: string; readonly execute: (...arguments_: any[]) => Promise<any> },
>(
  definitions: T[],
  step: CallLogStep,
  environment: NodeJS.ProcessEnv = process.env,
): T[] {
  const path = environment[CALL_LOG_ENVIRONMENT_VARIABLE]?.trim();
  if (!path) return definitions;
  if (!isAbsolute(path)) {
    throw new Error(`${CALL_LOG_ENVIRONMENT_VARIABLE} must be an absolute path.`);
  }
  const append = (
    definition: T,
    arguments_: readonly any[],
    startedAt: number,
    ok: boolean,
    text: string,
  ) => {
    try {
      const line = JSON.stringify({
        at: new Date(startedAt).toISOString(),
        ms: Date.now() - startedAt,
        ...step,
        tool: definition.name,
        callId: arguments_[0],
        arguments: arguments_[1],
        ok,
        bytes: Buffer.byteLength(text),
        text,
      });
      appendFileSync(path, `${line}\n`, { mode: 0o600 });
    } catch {
      // The log is evidence for the operator, never a reason to fail a step.
    }
  };
  return definitions.map((definition) => {
    const execute = definition.execute.bind(definition);
    return {
      ...definition,
      async execute(...arguments_: any[]) {
        const startedAt = Date.now();
        try {
          const result = await execute(...arguments_);
          append(definition, arguments_, startedAt, true, deliveredText(result));
          return result;
        } catch (error) {
          append(
            definition,
            arguments_,
            startedAt,
            false,
            error instanceof Error ? error.message : String(error),
          );
          throw error;
        }
      },
    };
  });
}
