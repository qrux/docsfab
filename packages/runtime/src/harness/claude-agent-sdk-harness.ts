// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * A workflow step held by the Claude Agent SDK instead of a Pi session.
 *
 * It uses the same skill checks, prompt, confined tools, and reply admission as
 * `PiHarness`. The SDK owns the turn loop, so this harness records no provider
 * request sizes, turn ledger, or execution lease, and Pi's lease ceilings and
 * cut-answer continuations do not apply. Answer paths that need Pi's raw
 * tool-call stream are refused rather than approximated.
 */
import { lstat, mkdir, readFile, realpath, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { validateToolArguments } from "@earendil-works/pi-ai";

import {
  ClaudePlanRequiredError,
  type ConversationTool,
  converseWithClaudeAgentSdk,
} from "../conversation-engine/claude-agent-sdk.js";
import { RepositoryPastedError } from "../conversation-engine/prompt-guard.js";
import { assertWorkflowActive } from "../execution/cancellation.js";
import {
  type HarnessStepInput,
  type HarnessStepResult,
  InferenceStepError,
} from "../execution/contracts.js";
import {
  resolveRejectedReplyShapePolicy,
  retainRejectedReplyShape,
} from "../execution/rejected-reply-retention.js";
import { HOST_WRITTEN_EVALUATION_FIELDS } from "../evaluation-report/evaluation-target.js";
import { classifyModelFailure } from "../model/context-budget.js";
import { createModelEvidence } from "../model/profile-evidence.js";
import { readVerifiedCatalogFile, verifyCatalogSkill } from "../skills/catalog-crate.js";
import {
  contractPlaceholderScope,
  EMPTY_CONTRACT_PLACEHOLDER_SCOPE,
  findContractPlaceholderInReply,
} from "../workflow-execution/contract-placeholders.js";
import { requiresTechnicalCorrection } from "../workflow-execution/source-obligation.js";
import { assertOriginalSourceAuthorityAdmission } from "../workflow-execution/source-obligation-authority.js";
import { documentationPlanWritePaths } from "../workflow-execution/plan-binding.js";
import { RawToolCallCapture } from "./answer-submission.js";
import { governedSkillVirtualRoot } from "./confined-tools.js";
import { hostFillRefusedJudgment, refusedWithNoRetryLeft } from "./cut-judgment.js";
import { isQualityArtifactEvaluator } from "./editorial-response-contract.js";
import { historyReaderForStep } from "./history-tools.js";
import {
  buildHostStepPrompt,
  PiHarness,
  requiresAdmittedReviewResponse,
  requiresStructuredResponseEnvelope,
  validateQualityCandidateToolBinding,
} from "./pi.js";
import {
  createDocsFabResourceLoader,
  expandGovernedSkillCommand,
  governedSkillBlock,
  loadQualityEvaluatorContract,
  loadWriterSourceFactMethod,
  VIRTUAL_WORKSPACE_CWD,
} from "./pi-session.js";
import { assemblePiStepTools } from "./pi-step/tool-assembly.js";
import { summarizeToolFailureCategories } from "./pi-tool-confine.js";
import { admitAuthoringRevisionReply } from "./reply-admission/authoring-revision.js";
import type { ReplyAdmissionContext } from "./reply-admission/context.js";
import { admitEditorialAssessmentReply } from "./reply-admission/editorial-assessment.js";
import {
  admitJudgmentReply,
  admittedReplySpan,
  judgmentRowKeyEvidence,
} from "./reply-admission/judgment.js";
import { admitPlannerReply, confirmProposedUpdatePlan } from "./reply-admission/planner.js";
import { admitQualityArtifactReply } from "./reply-admission/quality-artifact.js";
import { admitReviewResultReply } from "./reply-admission/review-result.js";
import { withCallLog } from "./call-log.js";
import {
  BOX_DIRECTORY_ENVIRONMENT_VARIABLE,
  openSandboxedShell,
  type SandboxedShell,
} from "./sandboxed-shell.js";
import {
  handsSystem,
  isTesterWriter,
  stockPromptFor,
  testerManual,
  testerPrompt,
  testerSystem,
  usesHands,
} from "./writer-orders.js";
import { runHostZeroSourceJudgment } from "./zero-source-judgment.js";

const STEP_MAX_TURNS = 200;
const STEP_TIMEOUT_MS = 1_800_000;
const TESTER_MAX_TURNS = 500;
const TESTER_TIMEOUT_MS = 5_400_000;

const TOOL_NAME_NOTE =
  "Your tools are named mcp__docsfab__<name>. Where instructions name a tool such as `read` or `grep`, use mcp__docsfab__read or mcp__docsfab__grep.";

type StepTools = Awaited<ReturnType<typeof assemblePiStepTools>>;

export class ClaudeAgentSdkHarness extends PiHarness {
  protected override async runStepObserved(input: HarnessStepInput): Promise<HarnessStepResult> {
    const replyShapePolicy = resolveRejectedReplyShapePolicy();
    assertWorkflowActive(input.signal);
    if (!input.evidenceIdentity) {
      throw new Error("The workflow step is missing its repository evidence identity.");
    }
    if (
      input.qualityAnswerRecords ||
      input.sourceObligationAnswerRecords ||
      input.answerSubmission?.path === "tool-call"
    ) {
      throw new Error("The claude-agent-sdk engine supports text answers only.");
    }
    assertSourceAuthority(input);
    const technicalVerification = validateQualityCandidateToolBinding(input);
    const historyReader = historyReaderForStep(
      input.step,
      input.repositoryWorkspace ?? this.options.repositoryWorkspace,
      input.toolCeiling,
      this.options.limits,
    );
    const grantedTools = this.grantedTools(input, historyReader !== undefined);

    const governedEvidence = await this.inspectSkill(input);
    const verifiedSkill = await verifyCatalogSkill({
      skillCrateDirectory: this.options.skillCrateDirectory,
      skillId: input.step.skill,
      grantedTools: this.skillPolicyTools(input),
    });
    if (!governedEvidence) throw new Error("The step's governed skill evidence is missing.");
    const skillId = verifiedSkill.skill.id;
    const skillContent = await readVerifiedCatalogFile(verifiedSkill, "SKILL.md");
    const zeroSource = await runHostZeroSourceJudgment(input);
    if (zeroSource) {
      input.onText?.(zeroSource.summary);
      return {
        ...zeroSource,
        model: createModelEvidence(this.executionProfile),
        skill: governedEvidence,
      };
    }
    const evaluatorContract = isQualityArtifactEvaluator(input)
      ? await loadQualityEvaluatorContract({
          skillCrateDirectory: this.options.skillCrateDirectory,
          qualityDirectory: this.options.qualityDirectory ?? "",
          selection: input.qualityProfileSelection!,
          ...(input.qualityEvaluationTarget
            ? { hostWrittenFields: HOST_WRITTEN_EVALUATION_FIELDS }
            : {}),
        })
      : "";
    const writerMethod =
      input.step.skill === "write-documentation" && !isTesterWriter(input.step)
        ? await loadWriterSourceFactMethod({
            skillCrateDirectory: this.options.skillCrateDirectory,
          })
        : "";
    const styleContext = this.boundStyleContext(input)?.prompt ?? "";

    const resources = createDocsFabResourceLoader({
      repositoryPath: input.repositoryPath,
      mode: input.step.mode,
      step: input.step,
    });
    await resources.reload();
    const instructionFiles = resources.getAgentsFiles().agentsFiles;
    const tester = isTesterWriter(input.step);
    const stockSystem = [
      resources.getSystemPrompt() ?? "",
      ...resources.getAppendSystemPrompt(),
      ...instructionFiles.map(
        ({ path, content }) =>
          `<project_instructions path="${path}">\n${content}\n</project_instructions>`,
      ),
      TOOL_NAME_NOTE,
      `Current working directory: ${VIRTUAL_WORKSPACE_CWD}`,
    ]
      .filter((part) => part.trim())
      .join("\n\n");
    const system = tester ? testerSystem(stockSystem) : stockSystem;

    const stepTools = await assemblePiStepTools({
      step: input,
      repositoryWorkspace: input.repositoryWorkspace ?? this.options.repositoryWorkspace,
      historyReader,
      grantedTools,
      skill: { name: skillId, directory: verifiedSkill.directory },
      limits: this.options.limits,
      qualityDirectory: this.options.qualityDirectory,
      toolOutputCapBytes: this.options.toolOutputCapBytes,
      toolResultRecall: this.options.toolResultRecall,
      reviewReadMaxObjectBytes: this.options.reviewReadMaxObjectBytes,
      technicalVerification,
      answerSubmission: this.executionProfile.answerSubmission,
      toolPath: false,
      rawToolCalls: new RawToolCallCapture(),
    });
    const { confinedTools, readEvidence } = stepTools;
    let turns = 0;
    readEvidence.bindTurnSource(() => turns);
    const activity = new Map<string, { calls: number; failures: number }>();
    const usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
    const collectAttemptEvidence = () => this.attemptEvidence(input, stepTools, activity, usage, turns);

    const boxed = tester && usesHands();
    // The hands cannot reach DocsFab's own assets, so b2 is not told about them.
    const governedAssets = confinedTools.governedSkillVirtualPath && !boxed
      ? [
          "",
          "",
          `Governed skill assets are read-only under ${confinedTools.governedSkillVirtualPath}/.`,
          ...(confinedTools.governedQualityVirtualPath
            ? [
                `Quality assets referenced by the skill are read-only under ${confinedTools.governedQualityVirtualPath}/.`,
              ]
            : []),
          "Access governed assets only with the granted read-only filesystem tools: read, grep, find, or ls.",
        ].join("\n")
      : "";
    const stockPrompt = buildHostStepPrompt(
      input,
      governedAssets + styleContext + evaluatorContract + writerMethod,
      this.executionProfile.profile.maxOutputTokens,
    );
    const hostPrompt = tester
      ? testerPrompt(stockPrompt)
      : stockPromptFor(stockPrompt, input);
    const placeholderScope = requiresStructuredResponseEnvelope(input)
      ? contractPlaceholderScope(hostPrompt)
      : EMPTY_CONTRACT_PLACEHOLDER_SCOPE;
    const skillBlock = governedSkillBlock(
      { id: skillId, virtualRoot: governedSkillVirtualRoot(skillId) },
      tester ? testerManual(skillContent.toString("utf8")) : skillContent.toString("utf8"),
    );
    const stepPrompt = expandGovernedSkillCommand(
      hostPrompt,
      skillId,
      boxed ? `${testerManual(skillContent.toString("utf8"))}\n\n` : skillBlock,
    );

    const tools = conversationTools(stepTools, activity, input.signal);
    let shell: SandboxedShell | undefined;
    let decodedReply: string | undefined;
    try {
      // Outside the activity counts: those are for DocsFab's own granted tools. The call log has it.
      if (tester) {
        shell = await openSandboxedShell(input.repositoryPath, input.step.id, process.env, boxed);
        tools.push(...shell.tools.map((tool) => loggedShell(tool, input)));
      }
      const reply = await converseWithClaudeAgentSdk({
        system: boxed ? handsSystem(join(shell!.box, "work")) : system,
        prompt: stepPrompt,
        model: this.executionProfile.modelId,
        ...(boxed ? { server: "hands", tools: tools.slice(-shell!.tools.length) } : { tools }),
        label: input.step.id,
        page: await writtenPages(input),
        thinking: this.executionProfile.profile.reasoning,
        effort: this.executionProfile.reasoningEffort,
        maxTurns: tester ? TESTER_MAX_TURNS : STEP_MAX_TURNS,
        maxOutputTokens: this.executionProfile.profile.maxOutputTokens,
        timeoutMs:
          this.executionProfile.compositionPolicy?.timeoutMs ??
          (tester ? TESTER_TIMEOUT_MS : STEP_TIMEOUT_MS),
        signal: input.signal,
        onTurn: () => {
          turns += 1;
        },
      }).catch((error: unknown) => {
        assertWorkflowActive(input.signal);
        const failure =
          error instanceof ClaudePlanRequiredError || error instanceof RepositoryPastedError
            ? { category: "invalid-request" as const, retryable: false }
            : classifyModelFailure(error);
        throw new InferenceStepError(
          `Model request failed [${failure.category}; retryable=${failure.retryable}]: ${
            error instanceof Error ? error.message : String(error)
          }`,
          failure.category,
          failure.retryable,
          collectAttemptEvidence(),
        );
      });
      assertWorkflowActive(input.signal);
      Object.assign(usage, reply.usage);
      if (boxed) await takePages(input, shell!.box, tools);
      const response = reply.text;
      if (!response.trim()) {
        throw new InferenceStepError(
          "Model returned a blank response.",
          "blank-response",
          true,
          collectAttemptEvidence(),
        );
      }
      decodedReply = response;
      const refuseContractPlaceholder = (text: string): void => {
        const rejection = findContractPlaceholderInReply(
          text,
          placeholderScope,
          replyShapePolicy.isDeclared,
        );
        if (!rejection) return;
        throw new InferenceStepError(
          "The response repeated a host contract placeholder instead of a value this run established.",
          "malformed-response",
          true,
          collectAttemptEvidence(),
          rejection,
        );
      };
      const admission: ReplyAdmissionContext = {
        decodedResponse: response,
        collectAttemptEvidence,
        refuseContractPlaceholder,
      };
      const answerBytes = (): Pick<HarnessStepResult, "answerBytes"> => {
        const span = admittedReplySpan(input, decodedReply);
        return span === undefined ? {} : { answerBytes: Buffer.byteLength(span, "utf8") };
      };

      // From here the order and the checks are PiHarness's own.
      let summary = response.trim();
      const planner = admitPlannerReply(input, summary, admission);
      if (planner?.outcome === "needs-input") {
        return {
          summary: planner.summary,
          outcome: "needs-input",
          planDiagnostic: planner.planDiagnostic,
          ...answerBytes(),
          ...collectAttemptEvidence(),
          skill: governedEvidence,
        };
      }
      let plan: Partial<HarnessStepResult> = {};
      if (planner) {
        const { planBinding, editorialDecisionProposal, planResponseSha256 } = planner;
        summary = planner.summary;
        const planProposedMode = await confirmProposedUpdatePlan(input, planner, admission);
        plan = {
          ...(planBinding ? { planBinding } : {}),
          ...(planResponseSha256 ? { planResponseSha256 } : {}),
          ...(planProposedMode ? { planProposedMode } : {}),
          ...(editorialDecisionProposal ? { editorialDecisionProposal } : {}),
        };
      }
      const editorial = admitEditorialAssessmentReply(input, summary, admission);
      summary = editorial.summary;
      const revision = admitAuthoringRevisionReply(input, summary, admission);
      summary = revision.summary;
      const judgment = await admitJudgmentReply(input, summary, admission).catch(
        (error: unknown) => {
          const floor = refusedWithNoRetryLeft(input, error)
            ? hostFillRefusedJudgment(input, error)
            : undefined;
          if (!floor) throw error;
          decodedReply = floor.reply;
          return admitJudgmentReply(input, floor.reply, admission, floor.coveragePolicy);
        },
      );
      summary = judgment.summary;
      const quality = admitQualityArtifactReply(input, summary, admission, {
        admission: editorial,
        skill: governedEvidence,
      });
      summary = admitReviewResultReply(input, quality.summary, admission);
      const { qualityArtifactCandidate } = quality;
      refuseContractPlaceholder(
        qualityArtifactCandidate
          ? JSON.stringify({
              evaluation: qualityArtifactCandidate.evaluation,
              qualityScore: qualityArtifactCandidate.qualityScore,
              reportMarkdown: qualityArtifactCandidate.reportMarkdown,
            })
          : response,
      );
      input.onText?.(requiresAdmittedReviewResponse(input) ? summary : response);
      const {
        verificationResult,
        sourceObligationProposal,
        technicalCorrectionEvidence,
        provisionalRichCandidateEvidence,
      } = judgment;
      if (input.step.id === "write-documentation" && input.planBinding) {
        for (const [index, path] of documentationPlanWritePaths(input.planBinding).entries()) {
          const page = await readFile(join(input.repositoryPath, path), "utf8").catch(() => "");
          await keepBeside(`draft-${index + 1}.md`, page);
        }
      }
      const observedSourceLines = confinedTools.getObservedSourceLines();
      const reviewReadObservation = confinedTools.getReviewReadObservation();
      const reviewChangeObservation = confinedTools.getReviewChangeObservation();
      const mutationBoundaryDenials = confinedTools.getMutationBoundaryDenials();
      return {
        summary,
        ...plan,
        ...(qualityArtifactCandidate ? { qualityArtifactCandidate } : {}),
        ...(verificationResult ? { verificationResult } : {}),
        ...(sourceObligationProposal ? { sourceObligationProposal } : {}),
        ...(technicalCorrectionEvidence ? { technicalCorrectionEvidence } : {}),
        ...(provisionalRichCandidateEvidence ? { provisionalRichCandidateEvidence } : {}),
        ...(revision.authoringRevisionAccounting
          ? { authoringRevisionAccounting: revision.authoringRevisionAccounting }
          : {}),
        ...(editorial.editorialAssessmentProposal
          ? { editorialAssessmentProposal: editorial.editorialAssessmentProposal }
          : {}),
        ...judgmentRowKeyEvidence(input, decodedReply, replyShapePolicy),
        ...answerBytes(),
        ...collectAttemptEvidence(),
        ...(mutationBoundaryDenials > 0 ? { mutationBoundaryDenials } : {}),
        ...(observedSourceLines ? { observedSourceLines } : {}),
        ...(reviewReadObservation ? { reviewReadObservation } : {}),
        ...(reviewChangeObservation ? { reviewChangeObservation } : {}),
        ...(instructionFiles.length > 0
          ? { repositoryInstructions: instructionFiles.map((file) => file.path) }
          : {}),
        skill: governedEvidence,
      };
    } catch (error) {
      throw retainRejectedReplyShape(
        error,
        admittedReplySpan(input, decodedReply),
        replyShapePolicy,
        [],
      );
    } finally {
      await shell?.close();
      confinedTools.disposeReviewReadObservation();
      confinedTools.disposeReviewChangeObservation();
    }
  }

  private attemptEvidence(
    input: HarnessStepInput,
    { confinedTools, confinedToolDefinitions, readEvidence }: StepTools,
    activity: ReadonlyMap<string, { readonly calls: number; readonly failures: number }>,
    usage: { input: number; output: number; cacheRead: number; cacheWrite: number },
    turns: number,
  ): NonNullable<InferenceStepError["evidence"]> {
    const byTool = [...activity]
      .map(([name, counts]) => ({ name, ...counts }))
      .sort((left, right) => left.name.localeCompare(right.name));
    const failedCalls = byTool.reduce((total, tool) => total + tool.failures, 0);
    const toolResultArchive = confinedTools.getToolResultArchive();
    const readEvidenceSnapshot = readEvidence.snapshot();
    const historyReads = confinedTools.getHistoryReads();
    const toolRefusals = confinedTools.getToolRefusals();
    const toolArgumentFiller = confinedTools.getToolArgumentFiller();
    const wrote = activity.has("write") || activity.has("edit");
    return {
      model: createModelEvidence(this.executionProfile),
      usage: {
        ...usage,
        total: usage.input + usage.output + usage.cacheRead + usage.cacheWrite,
        turns,
      },
      tools: {
        totalCalls: byTool.reduce((total, tool) => total + tool.calls, 0),
        failedCalls,
        byTool,
        failureCategories: summarizeToolFailureCategories(
          failedCalls,
          confinedTools.getFailureCategories(),
          0,
        ),
        presented: confinedToolDefinitions.map((definition) => definition.name).sort(),
        ...(toolResultArchive ? { toolResultArchive } : {}),
        ...(readEvidenceSnapshot ? { readEvidence: readEvidenceSnapshot } : {}),
        ...(historyReads ? { historyReads } : {}),
        ...(toolRefusals ? { toolRefusals } : {}),
        ...(toolArgumentFiller ? { toolArgumentFiller } : {}),
      },
      ...(input.step.mode === "write"
        ? { writeSettlement: wrote ? ("write-executed" as const) : ("no-write" as const) }
        : {}),
    };
  }
}

/** Pi's preparation and validation of a call's arguments, then DocsFab's own confined tool. */
function conversationTools(
  { confinedToolDefinitions }: StepTools,
  activity: Map<string, { calls: number; failures: number }>,
  signal: AbortSignal | undefined,
): ConversationTool[] {
  return confinedToolDefinitions.map((definition) => ({
    name: definition.name,
    description: definition.description,
    inputSchema: definition.parameters,
    async execute(callId, raw) {
      const counts = activity.get(definition.name) ?? { calls: 0, failures: 0 };
      activity.set(definition.name, counts);
      counts.calls += 1;
      try {
        const prepared = definition.prepareArguments ? definition.prepareArguments(raw) : raw;
        const parameters = validateToolArguments(definition, {
          type: "toolCall",
          id: callId,
          name: definition.name,
          arguments: prepared as Parameters<typeof validateToolArguments>[1]["arguments"],
        });
        const result = await definition.execute(
          callId,
          parameters,
          signal,
          undefined,
          undefined as never,
        );
        return result.content;
      } catch (error) {
        counts.failures += 1;
        throw error;
      }
    },
  }));
}

/** Evidence for the operator, next to the boxes; only when a box folder is configured. */
async function keepBeside(name: string, text: string): Promise<void> {
  const folder = process.env[BOX_DIRECTORY_ENVIRONMENT_VARIABLE]?.trim();
  if (!folder) return;
  await mkdir(folder, { recursive: true, mode: 0o700 });
  await writeFile(join(folder, name), text, { mode: 0o600 });
}

/** The planned pages as they stand: a later step's prompt may quote them. */
async function writtenPages(input: HarnessStepInput): Promise<string> {
  if (!input.planBinding) return "";
  const pages = documentationPlanWritePaths(input.planBinding).map((path) =>
    readFile(join(input.repositoryPath, path), "utf8").catch(() => ""),
  );
  return (await Promise.all(pages)).join("\n");
}

/** The planned page, and nothing else, from the box into the repository through DocsFab's own `write`. */
async function takePages(
  input: HarnessStepInput,
  box: string,
  tools: readonly ConversationTool[],
): Promise<void> {
  const write = tools.find((tool) => tool.name === "write");
  if (!write || !input.planBinding) throw new Error("The box's page has no way back.");
  for (const path of documentationPlanWritePaths(input.planBinding)) {
    const file = join(box, "work", path);
    const real = await realpath(file).catch(() => "");
    const info = real === file ? await lstat(file) : undefined;
    if (!info?.isFile() || info.size > 4 * 1024 * 1024) {
      throw new Error(`The writer left no page at ${path} in the box.`);
    }
    await write.execute(`from-box-${path}`, { path, content: await readFile(file, "utf8") });
  }
}

function loggedShell(tool: ConversationTool, input: HarnessStepInput): ConversationTool {
  const [logged] = withCallLog(
    [
      {
        name: tool.name,
        execute: async (callId: string, parameters: unknown) => ({
          content: await tool.execute(callId, parameters),
        }),
      },
    ],
    { runId: input.runId, workflow: input.workflow.name, stepId: input.step.id },
  );
  return {
    ...tool,
    execute: async (callId, parameters) => (await logged!.execute(callId, parameters)).content,
  };
}

function assertSourceAuthority(input: HarnessStepInput): void {
  if (!requiresTechnicalCorrection(input) || input.sourceObligationLedger?.schemaVersion !== 2) {
    return;
  }
  const refuse = (state: string) =>
    new InferenceStepError(
      `Technical correction original source authority admission is ${state}.`,
      "malformed-response",
      false,
    );
  if (!input.runId || !input.originalSourceAuthorityAdmission) throw refuse("missing");
  try {
    assertOriginalSourceAuthorityAdmission(input.originalSourceAuthorityAdmission, {
      runId: input.runId,
      descriptor: input.sourceObligationLedger.identity.originalSourceAuthority,
    });
  } catch {
    throw refuse("stale or invalid");
  }
}
