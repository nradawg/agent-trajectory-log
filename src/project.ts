/**
 * Projection, blame, and the diagnosis for a scope that is too inclusive.
 *
 * Projection deliberately drops incidental fields. They differ between
 * observations of the same node — that is what makes them incidental — so a
 * projection that included them would return whichever observation happened to
 * be first, and two processes replaying the same id would disagree. Excluding
 * a field from the id and then reading it back during replay is the same
 * mistake twice. The raw observations are still there on the node when you
 * want the wall-clock time or the request id for debugging.
 */

import {
  type Json,
  TrajectoryError,
  computeNodeId,
  digest,
  shortId,
} from './canonical.js';
import { type TrajectoryLog } from './log.js';

export interface ProjectedStep {
  readonly id: string;
  /** Position in the projection, root-most first. */
  readonly index: number;
  readonly parents: readonly string[];
  /** Identity fields only. See the note at the top of this file. */
  readonly identity: Readonly<Record<string, Json>>;
  readonly divergent: boolean;
}

/**
 * The deterministic linearisation of everything `head` depends on.
 *
 * Depth-first over parents in declared order, emitting a node after its
 * ancestors and never twice. Two tie-breaks were available and only this one
 * is safe: ordering by insertion would make the projection depend on the order
 * two concurrent workers happened to append in, and ordering by id would put
 * an unrelated branch's steps in the middle of a chain. Declared parent order
 * is already part of the id, so it is the only tie-break that is both stable
 * across processes and meaningful to a reader.
 *
 * Iterative rather than recursive because a real agent trajectory is thousands
 * of steps long and a recursive walk overflows the stack somewhere in the low
 * thousands, which surfaces as a crash rather than as a diagnosis.
 */
export function project(log: TrajectoryLog, head: string): ProjectedStep[] {
  const order = walk(log, [head]);
  return order.map((id, index) => {
    const node = log.node(id);
    return {
      id: node.id,
      index,
      parents: node.parents,
      identity: node.identity,
      divergent: node.divergent,
    };
  });
}

function walk(log: TrajectoryLog, from: readonly string[]): string[] {
  const emitted = new Set<string>();
  const out: string[] = [];
  for (const start of from) {
    log.node(start);
    const stack: { id: string; next: number }[] = [{ id: start, next: 0 }];
    while (stack.length > 0) {
      const top = stack[stack.length - 1] as { id: string; next: number };
      if (emitted.has(top.id)) {
        stack.pop();
        continue;
      }
      const parents = log.node(top.id).parents;
      if (top.next < parents.length) {
        const parent = parents[top.next] as string;
        top.next += 1;
        if (!emitted.has(parent)) stack.push({ id: parent, next: 0 });
        continue;
      }
      emitted.add(top.id);
      out.push(top.id);
      stack.pop();
    }
  }
  return out;
}

/** Every node `id` depends on, including `id` itself. */
export function ancestors(log: TrajectoryLog, id: string): Set<string> {
  return new Set(walk(log, [id]));
}

/**
 * The maximal common ancestors of two heads: shared nodes with no shared
 * descendant that is also shared. In a plain fork there is exactly one. With
 * merges there can be several, and that is not a case to paper over.
 */
export function commonAncestors(log: TrajectoryLog, a: string, b: string): string[] {
  const ancestorsOfA = ancestors(log, a);
  const shared = [...ancestors(log, b)].filter((id) => ancestorsOfA.has(id));
  const sharedSet = new Set(shared);
  // The shared set is ancestor-closed: anything above a shared node is above
  // both heads too. So a candidate is non-maximal exactly when one of its own
  // children is also shared, which is one pass rather than a reachability
  // query per pair.
  const maximal = shared.filter((candidate) =>
    log.children(candidate).every((child) => !sharedSet.has(child)),
  );
  return maximal.sort();
}

export interface FieldDifference {
  readonly field: string;
  readonly a: Json | undefined;
  readonly b: Json | undefined;
}

export interface ForkPoint {
  /** The last node both branches share. */
  readonly base: string;
  /** Steps on branch A after the base, root-most first. Empty if A is the base. */
  readonly a: readonly string[];
  readonly b: readonly string[];
  /** Identity fields that differ between the first step on each branch. */
  readonly divergedOn: readonly FieldDifference[];
  /** True when one head is an ancestor of the other, so nothing actually forked. */
  readonly fastForward: boolean;
}

/**
 * Where two branches parted, and on which identity field.
 *
 * This is the payoff for keeping the scope tight. If a volatile field is in
 * the identity list, every pair of heads forks at the root and `divergedOn`
 * names the timestamp instead of the decision, which is both the symptom and
 * the diagnosis.
 */
export function forkPoint(log: TrajectoryLog, a: string, b: string): ForkPoint {
  log.node(a);
  log.node(b);

  const candidates = commonAncestors(log, a, b);
  if (candidates.length === 0) {
    throw new TrajectoryError(
      `Heads ${shortId(a)} and ${shortId(b)} share no ancestor, so they are not two branches of one trajectory but two separate trajectories that happen to live in the same log. There is no fork point to report and reporting the root of either one would be a fabrication. Check that both came from the same starting step; roots() lists every root in this log.`,
      'noCommonAncestor',
    );
  }
  if (candidates.length > 1) {
    throw new TrajectoryError(
      `Heads ${shortId(a)} and ${shortId(b)} have ${candidates.length} maximal common ancestors (${candidates.map(shortId).join(', ')}) and therefore no single fork point. This happens when the branches were merged from overlapping histories. Picking one of the candidates would attribute the divergence to a step that is not where they actually parted, and the resulting blame would be confidently wrong, so no choice is made here. Call commonAncestors() to inspect all of them and project from the base you mean.`,
      'ambiguousForkPoint',
    );
  }

  const base = candidates[0] as string;
  const withinBase = ancestors(log, base);
  const branchA = walk(log, [a]).filter((id) => !withinBase.has(id));
  const branchB = walk(log, [b]).filter((id) => !withinBase.has(id));
  const fastForward = branchA.length === 0 || branchB.length === 0;

  const firstA = branchA[0];
  const firstB = branchB[0];
  const divergedOn: FieldDifference[] =
    firstA !== undefined && firstB !== undefined ? identityDiff(log, firstA, firstB) : [];

  return { base, a: branchA, b: branchB, divergedOn, fastForward };
}

function identityDiff(log: TrajectoryLog, a: string, b: string): FieldDifference[] {
  const left = log.node(a).identity;
  const right = log.node(b).identity;
  const fields = [...new Set([...Object.keys(left), ...Object.keys(right)])].sort();
  const out: FieldDifference[] = [];
  for (const field of fields) {
    const l = left[field];
    const r = right[field];
    const same = l === undefined && r === undefined ? true : l !== undefined && r !== undefined && digest(l) === digest(r);
    if (!same) out.push({ field, a: l, b: r });
  }
  return out;
}

export interface FieldDiagnosis {
  readonly field: string;
  /** Nodes whose identity carries this field. */
  readonly nodes: number;
  readonly distinctValues: number;
  readonly suspectedVolatile: boolean;
  readonly confidence: 'high' | 'low' | 'none';
  readonly reason: string;
  /** Distinct nodes this log would have if the field were incidental. An estimate. */
  readonly nodesIfExcluded: number;
  readonly nodesCollapsed: number;
}

export interface ScopeDiagnosis {
  readonly totalNodes: number;
  readonly fields: readonly FieldDiagnosis[];
  readonly suspects: readonly string[];
  readonly nodesIfSuspectsExcluded: number;
}

const ISO_TIMESTAMP = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?$/;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const OPAQUE_ID = /^(req|request|msg|message|run|trace|span|call|chatcmpl|resp|evt)[_-][A-Za-z0-9]{6,}$/;
const LONG_HEX = /^[0-9a-f]{16,}$/i;
const VOLATILE_NAME =
  /^(ts|time|timestamp|now|clock|created_?at|started_?at|finished_?at|request_?id|req_?id|trace_?id|span_?id|correlation_?id|idempotency_?key|nonce|attempt|latency_?ms|duration_?ms)$/i;

/**
 * Look for identity fields that are forcing forks without carrying meaning.
 *
 * This is the other half of the scope problem, and it is the loud half: too
 * many identity fields does not corrupt anything, it just means every branch
 * diverges at step one and no prefix is ever shared. The tell is a field that
 * takes a distinct value at every single node, especially one shaped like a
 * clock reading or a provider request id.
 *
 * `nodesIfExcluded` is the number that makes the case: it re-derives every id
 * with the field removed and counts what is left. It is an estimate, because
 * collapsing two parents can leave a merge node naming one parent twice, which
 * a real append would refuse.
 */
export function diagnoseScope(log: TrajectoryLog): ScopeDiagnosis {
  const nodes = log.nodesInOrder();
  const fields: FieldDiagnosis[] = [];
  const suspects: string[] = [];

  for (const field of log.scope.identity) {
    const values = new Set<string>();
    const shapes = new Set<string>();
    let count = 0;
    for (const node of nodes) {
      const value = node.identity[field];
      if (value === undefined) continue;
      count += 1;
      values.add(digest(value));
      shapes.add(shapeOf(value));
    }
    // One value that happens to look like a timestamp proves nothing. The
    // shape only counts as evidence when every value in the field has it.
    const matchedShape = shapes.size === 1 ? ([...shapes][0] as string) : '';

    // Never repeating is necessary evidence but not sufficient: the input of
    // each step in a five-step plan never repeats either, and moving that out
    // of the id would be the catastrophic mistake, not the annoying one. So a
    // field is only named as a suspect when its values or its name also look
    // like something a provider or a clock generated.
    const allDistinct = count >= 3 && values.size === count;
    const nameLooksVolatile = VOLATILE_NAME.test(field);
    const confidence: FieldDiagnosis['confidence'] = !allDistinct
      ? 'none'
      : matchedShape !== ''
        ? 'high'
        : nameLooksVolatile
          ? 'low'
          : 'none';
    const suspected = confidence !== 'none';

    const nodesIfExcluded = countWithout(log, new Set([field]));
    // Removing one volatile field while another is still unique at every node
    // collapses nothing, and reporting "would leave 10 nodes instead of 10"
    // reads as evidence the field is innocent when it is the opposite.
    const effect =
      nodesIfExcluded < log.size
        ? `Moving it to scope.incidental would leave ${nodesIfExcluded} nodes instead of ${log.size}.`
        : `Moving it out on its own would still leave all ${log.size} nodes, because another identity field is also distinct at every node; the suspects have to come out together, and nodesIfSuspectsExcluded is the number that matters.`;
    const evidence = [
      matchedShape !== '' ? `its values have the shape of ${matchedShape}` : '',
      nameLooksVolatile ? `its name is one commonly used for a clock reading or a request id` : '',
    ].filter((part) => part !== '');
    const reason = suspected
      ? `"${field}" took a distinct value at every one of its ${count} nodes, and ${evidence.join(', and ')}. An identity field that never repeats forces a fork at every step, so no two branches share a prefix and nothing downstream can be reused. ${effect}`
      : allDistinct
        ? `"${field}" took a distinct value at all ${count} of its nodes, but neither its name nor its values look like a clock reading or an opaque provider id, so it is left alone — a step's own input never repeats either, and removing that from the id would merge unrelated states. Moving it to scope.incidental would leave ${nodesIfExcluded} nodes instead of ${log.size}, if you decide it is volatile after all.`
        : `"${field}" took ${values.size} distinct value${values.size === 1 ? '' : 's'} across ${count} node${count === 1 ? '' : 's'}, which is consistent with a field that carries meaning.`;

    if (suspected) suspects.push(field);
    fields.push({
      field,
      nodes: count,
      distinctValues: values.size,
      suspectedVolatile: suspected,
      confidence,
      reason,
      nodesIfExcluded,
      nodesCollapsed: log.size - nodesIfExcluded,
    });
  }

  return {
    totalNodes: log.size,
    fields,
    suspects,
    nodesIfSuspectsExcluded: suspects.length === 0 ? log.size : countWithout(log, new Set(suspects)),
  };
}

function shapeOf(value: Json): string {
  if (typeof value === 'string') {
    if (ISO_TIMESTAMP.test(value)) return 'an ISO-8601 timestamp';
    if (UUID.test(value)) return 'a UUID';
    if (OPAQUE_ID.test(value)) return 'an opaque provider id';
    if (LONG_HEX.test(value)) return 'a long hex identifier';
    return '';
  }
  if (typeof value === 'number' && Number.isFinite(value)) {
    const abs = Math.abs(value);
    if (abs >= 1e12 && abs < 4e12) return 'a Unix timestamp in milliseconds';
    if (abs >= 1e9 && abs < 4e9) return 'a Unix timestamp in seconds';
  }
  return '';
}

/**
 * Re-derive the whole DAG with some identity fields removed and count the
 * distinct nodes. Nodes are visited in append order, which is always a valid
 * topological order, so a parent's new id is always known before its child's.
 */
function countWithout(log: TrajectoryLog, drop: ReadonlySet<string>): number {
  const remap = new Map<string, string>();
  const ids = new Set<string>();
  for (const node of log.nodesInOrder()) {
    const parents = node.parents.map((parent) => remap.get(parent) ?? parent);
    const identity: Record<string, Json> = {};
    for (const [key, value] of Object.entries(node.identity)) {
      if (!drop.has(key)) identity[key] = value;
    }
    const { id } = computeNodeId(parents, identity);
    remap.set(node.id, id);
    ids.add(id);
  }
  return ids.size;
}
