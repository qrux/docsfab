// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import {
  type ConversationEngineId,
  resolveConversationEngine,
} from "../conversation-engine/select.js";
import type { AgentHarness } from "../execution/contracts.js";
import { ClaudeAgentSdkHarness } from "./claude-agent-sdk-harness.js";
import { PiHarness, type PiHarnessOptions } from "./pi.js";

/** The step worker for the selected conversation engine. Pi unless the operator chose another. */
export function createStepHarness(
  options: PiHarnessOptions,
  engine: ConversationEngineId = resolveConversationEngine(),
): AgentHarness {
  return engine === "claude-agent-sdk"
    ? new ClaudeAgentSdkHarness(options)
    : new PiHarness(options);
}
