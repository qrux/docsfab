// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import {
  HANDS_ENVIRONMENT_VARIABLE,
  openSandboxedShell,
  shellConfigured,
} from "../src/harness/sandboxed-shell.js";

describe("sandboxed shell", () => {
  it("is off unless configured, and only for the checking steps", () => {
    const on = { [HANDS_ENVIRONMENT_VARIABLE]: "/somewhere/hands" };
    expect(shellConfigured("verify-technical-accuracy", {})).toBe(false);
    expect(shellConfigured("verify-technical-accuracy", on)).toBe(true);
    expect(shellConfigured("verify-revised-technical-accuracy", on)).toBe(true);
    expect(shellConfigured("derive-source-obligations", on)).toBe(false);
    expect(shellConfigured("write-documentation", on)).toBe(false);
  });

  it("refuses to start without its sandbox instead of running unsealed", async () => {
    await expect(
      openSandboxedShell("/workspace", "verify-technical-accuracy", {
        [HANDS_ENVIRONMENT_VARIABLE]: "relative/hands",
      }),
    ).rejects.toThrow(/must be an absolute path/u);
  });
});
