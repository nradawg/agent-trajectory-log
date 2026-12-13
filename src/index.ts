/**
 * agent-trajectory-log — an append-only, content-addressed DAG of agent steps,
 * with forks that share a prefix and a projection that is the same in every
 * process that reads it.
 *
 * Every node id is a hash of the step's identity fields together with its
 * parents' ids, so two runs that did the same thing land on the same node and
 * a run that did something different forks. The entire design rests on one
 * decision, made once per log and impossible to defer:
 *
 *   WHICH FIELDS GO INTO THE ID.
 *
 * Both mistakes are cheap to make and only one of them is loud.
 *
 * TOO INCLUSIVE. Leave a wall-clock timestamp or a provider request id in the
 * identity set and every step is unique by construction. Two runs of the same
 * agent over the same input fork at step one and never rejoin; the DAG becomes
 * a fan of parallel chains, no branch shares a cached prefix with any other,
 * and `forkPoint` blames the timestamp instead of the decision. This is
 * annoying and expensive, and you can see it in the shape of the graph.
 *
 * TOO EXCLUSIVE. Leave the model id or the tool schema version out and two
 * genuinely different states collapse onto one node. Nothing errors. Replay
 * from that id returns a step recorded under a different model, blame points
 * at an ancestor that never ran, and the deduplicated node reports one outcome
 * for two runs that produced different ones. This is silent, and it stays
 * silent until something downstream is wrong for reasons that make no sense.
 *
 * So this module refuses to guess. A field the scope does not classify stops
 * the append (`unclassifiedField`); an identity field missing from a step stops
 * the append (`missingIdentityField`). And when a step supplies an `outcome`,
 * reaching one node twice with two different outcomes stops the append too
 * (`scopeTooExclusive`) — that is the silent failure caught at the moment it
 * happens, with the incidental fields that differed named as the suspects.
 *
 * In the other direction, `diagnoseScope` reads the finished log and reports
 * identity fields that never repeat, along with how many nodes would collapse
 * if each were moved out of the id.
 */

export {
  type ErrorCode,
  type Json,
  type Scope,
  FORMAT_VERSION,
  TrajectoryError,
  compileScope,
  computeNodeId,
  digest,
  encode,
  normalize,
  shortId,
} from './canonical.js';

export {
  type AppendInput,
  type AppendResult,
  type LogEntry,
  type LogOptions,
  type LogSnapshot,
  type Observation,
  type TrajectoryNode,
  TrajectoryLog,
} from './log.js';

export {
  type FieldDiagnosis,
  type FieldDifference,
  type ForkPoint,
  type ProjectedStep,
  type ScopeDiagnosis,
  ancestors,
  commonAncestors,
  diagnoseScope,
  forkPoint,
  project,
} from './project.js';

export {
  type CallReference,
  type TranscriptOptions,
  type TranscriptResult,
  TRANSCRIPT_SCOPE,
  appendTranscript,
} from './transcript.js';
