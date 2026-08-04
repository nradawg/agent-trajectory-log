/**
 * The append-only store.
 *
 * Nothing is ever mutated or removed. Appending a step that hashes to an
 * existing id does not overwrite that node; it files another observation
 * against it. That distinction is what makes the log useful for blame: the
 * node is the state, the observations are the times you were in it, and the
 * incidental data that differed between them is still there to read.
 *
 * The DAG is acyclic by construction rather than by check. A node's id commits
 * to its parents' ids and every parent must already exist, so a node can only
 * become its own ancestor by an appender that predicted a SHA-256 output.
 */

import {
  type CompiledScope,
  type Json,
  type Scope,
  TrajectoryError,
  compileScope,
  computeNodeId,
  digest,
  normalize,
  shortId,
  splitFields,
  FORMAT_VERSION,
} from './canonical.js';

export interface AppendInput {
  /** Ids of the steps this one follows. Empty or omitted starts a new root. */
  readonly parents?: readonly string[];
  /** Every key must be classified by the scope. */
  readonly fields: Readonly<Record<string, unknown>>;
  /**
   * What the step produced — a response digest, a tool result, an exit code.
   * Never part of the id: it is the thing identity is supposed to determine.
   * Supplying it turns that claim into a checked assertion.
   */
  readonly outcome?: unknown;
}

export interface Observation {
  /** Identity and incidental fields together, normalised and frozen. */
  readonly fields: Readonly<Record<string, Json>>;
  readonly outcome?: Json;
  readonly outcomeDigest?: string;
}

export interface TrajectoryNode {
  readonly id: string;
  readonly parents: readonly string[];
  readonly identity: Readonly<Record<string, Json>>;
  /** True when the same node produced different outcomes and the log was told to record rather than refuse. */
  readonly divergent: boolean;
  readonly observations: readonly Observation[];
}

export interface AppendResult {
  readonly id: string;
  /** False when the step deduplicated onto a node that already existed. */
  readonly created: boolean;
}

export interface LogEntry {
  readonly parents: readonly string[];
  readonly fields: Readonly<Record<string, Json>>;
  readonly outcome?: Json;
}

export interface LogSnapshot {
  readonly format: string;
  readonly scope: Scope;
  readonly entries: readonly LogEntry[];
}

export interface LogOptions {
  readonly scope: Scope;
  /**
   * What to do when one node yields two different outcomes.
   *
   * 'error' (the default) treats it as a scope bug, because that is what it
   * almost always is. 'record' is for genuinely nondeterministic steps —
   * sampling above temperature zero, a clock-reading tool — where the outcome
   * is worth keeping but is not a function of the state.
   */
  readonly onDivergentOutcome?: 'error' | 'record';
}

interface InternalNode {
  readonly id: string;
  readonly parents: readonly string[];
  readonly identity: Readonly<Record<string, Json>>;
  /** Kept so that an id clash can be told apart from a genuine dedupe. */
  readonly encoded: string;
  readonly observations: Observation[];
  outcomeDigest?: string;
  /** Index into observations of the append that first fixed the outcome. */
  outcomeSource?: number;
  divergent: boolean;
}

export class TrajectoryLog {
  readonly #scope: CompiledScope;
  readonly #onDivergent: 'error' | 'record';
  readonly #nodes = new Map<string, InternalNode>();
  readonly #children = new Map<string, Set<string>>();
  readonly #entries: LogEntry[] = [];

  constructor(options: LogOptions) {
    this.#scope = compileScope(options.scope);
    this.#onDivergent = options.onDivergentOutcome ?? 'error';
  }

  get scope(): Scope {
    return this.#scope.source;
  }

  /** Number of distinct nodes. Always at most the number of appends. */
  get size(): number {
    return this.#nodes.size;
  }

  /** Number of appends, including those that deduplicated. */
  get appends(): number {
    return this.#entries.length;
  }

  append(input: AppendInput): AppendResult {
    const parents = this.#resolveParents(input.parents ?? []);
    const { identity, incidental } = splitFields(input.fields, this.#scope);
    const { id, encoded } = computeNodeId(parents, identity);

    const outcome = input.outcome === undefined ? undefined : normalize(input.outcome, 'outcome');
    const outcomeDigest = outcome === undefined ? undefined : digest(outcome);

    const fields = Object.freeze({ ...identity, ...incidental });
    const observation: Observation = Object.freeze(
      outcome === undefined ? { fields } : { fields, outcome, outcomeDigest },
    );
    const entry: LogEntry = Object.freeze(
      outcome === undefined ? { parents, fields } : { parents, fields, outcome },
    );

    const existing = this.#nodes.get(id);
    if (existing) {
      // Storing the canonical bytes costs memory and buys the one check that
      // cannot be recovered afterwards: a dedupe and a hash collision look
      // identical from the id alone, and one of them is silent corruption.
      if (existing.encoded !== encoded) {
        throw new TrajectoryError(
          `Two different steps produced the same trajectory id ${shortId(id)} from different canonical encodings. That is either a SHA-256 collision or a bug in this module, not a mistake in your data, and continuing would merge two unrelated states onto one node. Do not write to this log again; report the two encodings, which are ${existing.encoded.length} and ${encoded.length} bytes long.`,
          'collision',
        );
      }
      // Checked before anything is recorded, so a refused append leaves the
      // log exactly as it was.
      if (outcomeDigest !== undefined && existing.outcomeDigest !== undefined) {
        this.#checkOutcome(existing, outcomeDigest, observation);
      }
      existing.observations.push(observation);
      if (outcomeDigest !== undefined && existing.outcomeDigest === undefined) {
        existing.outcomeDigest = outcomeDigest;
        existing.outcomeSource = existing.observations.length - 1;
      }
      this.#entries.push(entry);
      return { id, created: false };
    }

    const node: InternalNode = {
      id,
      parents,
      identity: Object.freeze(identity),
      encoded,
      observations: [observation],
      divergent: false,
      ...(outcomeDigest === undefined ? {} : { outcomeDigest, outcomeSource: 0 }),
    };
    this.#nodes.set(id, node);
    this.#children.set(id, new Set());
    for (const parent of parents) this.#children.get(parent)?.add(id);
    this.#entries.push(entry);
    return { id, created: true };
  }

  #checkOutcome(node: InternalNode, incoming: string, observation: Observation): void {
    if (node.outcomeDigest === incoming) return;
    if (this.#onDivergent === 'record') {
      node.divergent = true;
      return;
    }

    const source = node.observations[node.outcomeSource ?? 0];
    const differing: string[] = [];
    if (source) {
      for (const field of this.#scope.incidental) {
        const before = source.fields[field];
        const after = observation.fields[field];
        if (encodeOrAbsent(before) !== encodeOrAbsent(after)) differing.push(field);
      }
    }

    const suspects =
      differing.length > 0
        ? `The incidental fields that differ between the two appends are the suspects: ${differing.map((f) => `"${f}"`).join(', ')}.`
        : `No incidental field differs between the two appends, so whatever changed the outcome is not in the step record at all — hidden process state, a stateful tool, or sampling.`;

    throw new TrajectoryError(
      `Trajectory node ${shortId(node.id)} was reached twice with identical identity fields but produced two different outcomes (${shortId(node.outcomeDigest ?? '')} and ${shortId(incoming)}). A trajectory id promises that the same id means the same state, so this is the log telling you the scope is too exclusive: something that decides the outcome is being left out of it, and every replay from this node will return one of the two outcomes arbitrarily while blame attributes both to the same step. ${suspects} Move whichever of them determines the outcome into scope.identity. If the step is genuinely nondeterministic, stop passing an outcome for it, or construct the log with { onDivergentOutcome: 'record' } to keep both observations and mark the node divergent.`,
      'scopeTooExclusive',
    );
  }

  #resolveParents(parents: readonly string[]): readonly string[] {
    const seen = new Set<string>();
    for (const parent of parents) {
      if (seen.has(parent)) {
        throw new TrajectoryError(
          `Parent ${shortId(parent)} is listed twice in this step's parents. Parent order is part of the trajectory id because projection walks parents in the order they are declared, so a repeated parent changes the id without changing the ancestry and makes one logical merge hash two different ways. List each parent exactly once.`,
          'duplicateParent',
        );
      }
      if (!this.#nodes.has(parent)) {
        throw new TrajectoryError(
          `Parent ${shortId(parent)} is not in this log, so the step cannot be appended. A trajectory id commits to its parents' ids, so a node built on a parent that does not exist would have an ancestry that can never be resolved and a projection that stops at a hole. Append the parent step first, or omit parents to start a new root.`,
          'unknownParent',
        );
      }
      seen.add(parent);
    }
    return Object.freeze([...parents]);
  }

  has(id: string): boolean {
    return this.#nodes.has(id);
  }

  node(id: string): TrajectoryNode {
    const node = this.#nodes.get(id);
    if (!node) {
      throw new TrajectoryError(
        `No node with id ${shortId(id)} exists in this log. Ids are derived from content, so an id that does not resolve usually means the step was assembled slightly differently than when it was appended — a reordered array, a changed model id, a field that moved between the identity and incidental lists. Compare the step you hashed against the one you appended, or list what is here with heads() and roots().`,
        'unknownNode',
      );
    }
    return {
      id: node.id,
      parents: node.parents,
      identity: node.identity,
      divergent: node.divergent,
      observations: node.observations,
    };
  }

  /**
   * Nodes in append order. Because every parent must exist before its child is
   * appended, this is always a valid topological order, which saves callers
   * from re-deriving one.
   */
  nodesInOrder(): TrajectoryNode[] {
    return [...this.#nodes.keys()].map((id) => this.node(id));
  }

  /** Sorted by id, so the result does not depend on the order steps arrived in. */
  children(id: string): string[] {
    this.node(id);
    return [...(this.#children.get(id) ?? [])].sort();
  }

  roots(): string[] {
    const out: string[] = [];
    for (const node of this.#nodes.values()) if (node.parents.length === 0) out.push(node.id);
    return out.sort();
  }

  /** Nodes no other node builds on. One per live branch. */
  heads(): string[] {
    const out: string[] = [];
    for (const id of this.#nodes.keys()) {
      if ((this.#children.get(id)?.size ?? 0) === 0) out.push(id);
    }
    return out.sort();
  }

  divergentNodes(): string[] {
    const out: string[] = [];
    for (const node of this.#nodes.values()) if (node.divergent) out.push(node.id);
    return out.sort();
  }

  /**
   * The snapshot is the append log itself, not the derived DAG, and that is
   * deliberate. Reloading replays every append through the same checks, so a
   * snapshot cannot smuggle in a node whose id does not match its content: an
   * edited field re-derives to a different id and every child that named the
   * old id fails to resolve. There is no separate integrity field to forge.
   */
  toJSON(): LogSnapshot {
    return { format: FORMAT_VERSION, scope: this.#scope.source, entries: [...this.#entries] };
  }

  static from(snapshot: LogSnapshot, options?: { onDivergentOutcome?: 'error' | 'record' }): TrajectoryLog {
    if (snapshot?.format !== FORMAT_VERSION) {
      throw new TrajectoryError(
        `This snapshot declares format ${JSON.stringify(snapshot?.format)}, but this build writes and reads ${FORMAT_VERSION}. Ids are derived from the encoding, so loading a snapshot written under a different encoding would silently produce different ids for the same steps and quietly invalidate every id already recorded elsewhere. Re-derive the log with the version that wrote it, or migrate the entries deliberately.`,
        'badSnapshot',
      );
    }
    if (!snapshot.scope || !Array.isArray(snapshot.entries)) {
      throw new TrajectoryError(
        `This snapshot is missing its scope or its entries array. Both are required: the entries are the append log and the scope is the only record of which fields were treated as identity when those entries were written. Without the scope the same entries would produce different ids, so it cannot be defaulted.`,
        'badSnapshot',
      );
    }

    const log = new TrajectoryLog({ scope: snapshot.scope, ...options });
    for (let i = 0; i < snapshot.entries.length; i++) {
      const entry = snapshot.entries[i];
      if (!entry || typeof entry !== 'object' || !entry.fields) {
        throw new TrajectoryError(
          `Snapshot entry ${i} is not a step record with a "fields" object. Entries are replayed in order to rebuild the log, so one malformed entry makes every id after it unresolvable. Repair or remove the entry.`,
          'badSnapshot',
        );
      }
      try {
        log.append({ parents: entry.parents ?? [], fields: entry.fields, ...('outcome' in entry ? { outcome: entry.outcome } : {}) });
      } catch (error) {
        const reason = error instanceof Error ? error.message : String(error);
        throw new TrajectoryError(
          `Snapshot entry ${i} could not be replayed: ${reason}`,
          error instanceof TrajectoryError ? error.code : 'badSnapshot',
        );
      }
    }
    return log;
  }

  /**
   * Re-derive every id from the node it is filed under. This cannot fail for a
   * log built only through append(), which is the point: it is a cheap assertion
   * that nothing has reached in and mutated the store.
   */
  verify(): void {
    for (const node of this.#nodes.values()) {
      const { id } = computeNodeId(node.parents, node.identity);
      if (id !== node.id) {
        throw new TrajectoryError(
          `Node ${shortId(node.id)} re-derives to ${shortId(id)}, so its stored content no longer matches the id it is filed under. Something mutated the log in place. Every id downstream of this node is now meaningless; rebuild the log from its snapshot.`,
          'collision',
        );
      }
      for (const parent of node.parents) {
        if (!this.#nodes.has(parent)) {
          throw new TrajectoryError(
            `Node ${shortId(node.id)} names parent ${shortId(parent)}, which is not in this log. Projection from any descendant would stop at the hole. Rebuild the log from its snapshot.`,
            'unknownParent',
          );
        }
      }
    }
  }
}

/** Distinguishes an absent field from one that is present and undefined-like. */
function encodeOrAbsent(value: Json | undefined): string {
  return value === undefined ? ' absent' : digest(value);
}
