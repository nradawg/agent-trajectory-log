/**
 * Canonical encoding and scope classification.
 *
 * A trajectory id is a promise: the same id means the same state. Everything
 * in this file exists to keep that promise honest in both directions, because
 * both directions fail silently in different ways.
 *
 * The encoding is a self-delimiting, type-tagged, key-sorted byte string, not
 * `JSON.stringify`. `JSON.stringify` is wrong here on at least six counts, and
 * every one of them either splits a node that should be shared or merges two
 * nodes that should not be:
 *
 *   {a:1,b:2} and {b:2,a:1} serialise differently, so a step assembled by two
 *   different code paths forks the DAG and nothing downstream shares a cache
 *   prefix, even though the two states are identical.
 *
 *   NaN, Infinity and -Infinity all serialise to `null`, so a step carrying a
 *   failed computation hashes to the same id as a step carrying no value.
 *
 *   {a: undefined, b: 1} and {b: 1} serialise identically, so dropping a field
 *   by accident is indistinguishable from never having had it.
 *
 *   ["a","b"] and {"0":"a","1":"b"} do not collide under stringify, but any
 *   naive join-the-values scheme merges them.
 *
 *   Concatenating values with a separator lets {"a":"b|c"} and {"a|b":"c"} land
 *   on the same bytes. Length prefixes are what make that impossible.
 *
 *   A Date, a Map or a class instance serialises to something that is not its
 *   contents, so two different objects reach the same id.
 *
 * Every one of these is refused or normalised below, and the ones that are
 * refused are refused with an error rather than repaired, because a repair is
 * a guess about which of two states the caller meant.
 */

import { createHash } from 'node:crypto';

/** The subset of values a step field may hold. Anything else is refused. */
export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export type ErrorCode =
  | 'badScope'
  | 'unclassifiedField'
  | 'missingIdentityField'
  | 'unencodable'
  | 'unknownParent'
  | 'duplicateParent'
  | 'unknownNode'
  | 'collision'
  | 'scopeTooExclusive'
  | 'noCommonAncestor'
  | 'ambiguousForkPoint'
  | 'badSnapshot'
  | 'badTranscript';

export class TrajectoryError extends Error {
  constructor(
    message: string,
    readonly code: ErrorCode,
  ) {
    super(message);
    this.name = 'TrajectoryError';
  }
}

/**
 * Baked into every id. Any change to the encoding below must bump this, so
 * that ids minted by an older version cannot be mistaken for ids minted by a
 * newer one — a silently re-encoded log is exactly the corruption this module
 * exists to prevent.
 */
export const FORMAT_VERSION = 'agent-trajectory-log/1';

/**
 * A cycle in the input would recurse forever, and a very deep object would
 * overflow the stack inside a hash function, which surfaces as a crash rather
 * than a diagnosis. Sixty-four levels is far past anything a step record needs.
 */
const MAX_DEPTH = 64;

/**
 * A lone surrogate is not valid UTF-8. `Buffer.from` replaces it with U+FFFD,
 * so "\ud800" and "�" would encode to identical bytes and share a node.
 */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/**
 * Sorted by UTF-8 byte order rather than by JavaScript's default comparison,
 * which orders UTF-16 code units. The two disagree above the BMP, and a log
 * written by a JavaScript producer and verified by a Go or Python consumer has
 * to agree on the bytes or every id differs.
 */
function byUtf8(a: string, b: string): number {
  return Buffer.compare(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8'));
}

/**
 * Validate, deep-copy and canonically order a value.
 *
 * The copy is not incidental. A caller that mutates the object it passed in
 * would otherwise change what the log reports without changing the id it was
 * filed under, which is the same corruption as a hash collision and harder to
 * find. The copies are frozen for the same reason.
 */
export function normalize(value: unknown, path = '$'): Json {
  return walk(value, path, 0, new Set<object>());
}

function walk(value: unknown, path: string, depth: number, stack: Set<object>): Json {
  if (depth > MAX_DEPTH) {
    throw new TrajectoryError(
      `The value at ${path} is nested more than ${MAX_DEPTH} levels deep, which this log refuses to encode. Deep nesting in a step record is almost always an object graph that was captured by accident, and hashing it would either overflow the stack or bake an unbounded amount of unrelated state into the trajectory id. Flatten the field or summarise it before appending the step.`,
      'unencodable',
    );
  }

  if (value === null) return null;

  const type = typeof value;

  if (type === 'boolean') return value as boolean;

  if (type === 'number') {
    const n = value as number;
    if (!Number.isFinite(n)) {
      throw new TrajectoryError(
        `The value at ${path} is the number ${String(n)}, which cannot be canonically encoded. JSON.stringify turns NaN, Infinity and -Infinity all into null, so a step carrying a failed computation would hash to the same trajectory id as a step carrying no value at all, and the two would silently share one node. Replace it with null, with a string such as "NaN", or with a finite number before appending the step.`,
        'unencodable',
      );
    }
    return n;
  }

  if (type === 'string') {
    const s = value as string;
    if (LONE_SURROGATE.test(s)) {
      throw new TrajectoryError(
        `The string at ${path} contains an unpaired UTF-16 surrogate, which is not valid UTF-8. Encoding it would replace the surrogate with U+FFFD, so this string and any other string that differs only in its unpaired surrogates would hash to one trajectory id. Repair or strip the surrogate before appending the step.`,
        'unencodable',
      );
    }
    return s;
  }

  if (type === 'undefined') {
    throw new TrajectoryError(
      `The value at ${path} is undefined, which this log refuses to encode. JSON.stringify drops undefined-valued keys entirely, so a step that failed to set a field would hash to the same trajectory id as a step that never had that field, and a bug that silently loses data would look like a cache hit. Use null if the field is meaningfully empty, or omit the key and declare it incidental in the scope.`,
      'unencodable',
    );
  }

  if (type === 'bigint' || type === 'symbol' || type === 'function') {
    throw new TrajectoryError(
      `The value at ${path} is a ${type}, which has no canonical JSON encoding. Encoding it would require a lossy conversion, and two different values that convert to the same text would share one trajectory id. Convert it yourself to a string or a finite number so the conversion is explicit and reviewable.`,
      'unencodable',
    );
  }

  const obj = value as object;

  if (stack.has(obj)) {
    throw new TrajectoryError(
      `The value at ${path} contains a reference cycle. A cycle has no finite canonical encoding, so it cannot be hashed into a trajectory id at all. Break the cycle or replace the offending reference with an identifier before appending the step.`,
      'unencodable',
    );
  }

  if (Array.isArray(obj)) {
    stack.add(obj);
    const out: Json[] = [];
    for (let i = 0; i < obj.length; i++) {
      // A sparse array reads holes as undefined, so [ ,1] and [undefined,1]
      // are indistinguishable after encoding. Refuse rather than pick one.
      if (!(i in obj)) {
        throw new TrajectoryError(
          `The array at ${path} has a hole at index ${i}. A hole and an explicit undefined encode identically, so two different arrays would reach one trajectory id. Fill the hole with null or rebuild the array densely before appending the step.`,
          'unencodable',
        );
      }
      out.push(walk((obj as unknown[])[i], `${path}[${i}]`, depth + 1, stack));
    }
    stack.delete(obj);
    // Frozen for the reason given on normalize(); the cast is only to keep the
    // public Json type free of `readonly`, which would infect every caller.
    return Object.freeze(out) as Json[];
  }

  const proto: unknown = Object.getPrototypeOf(obj);
  if (proto !== Object.prototype && proto !== null) {
    const name = obj.constructor?.name ?? 'object';
    throw new TrajectoryError(
      `The value at ${path} is a ${name}, not a plain object. Class instances, Date, Map, Set and RegExp all lose their contents when encoded as JSON — a Map encodes as {} and so does every other Map — so unrelated values would collapse onto one trajectory id. Convert it to a plain object or a string yourself, so the projection into the id is one you chose.`,
      'unencodable',
    );
  }

  if (Object.getOwnPropertySymbols(obj).length > 0) {
    throw new TrajectoryError(
      `The object at ${path} has symbol-keyed properties, which Object.keys does not see and this encoding therefore cannot include. Two objects differing only in symbol keys would hash to one trajectory id while behaving differently. Move the data to string keys before appending the step.`,
      'unencodable',
    );
  }

  const enumerable = Object.keys(obj);
  if (Object.getOwnPropertyNames(obj).length !== enumerable.length) {
    throw new TrajectoryError(
      `The object at ${path} has non-enumerable own properties, which this encoding does not see. They would be excluded from the trajectory id while still being part of the value, so two different states would share one node. Copy the object into a plain enumerable one before appending the step.`,
      'unencodable',
    );
  }

  stack.add(obj);
  const record = obj as Record<string, unknown>;
  const out: Record<string, Json> = {};
  for (const key of enumerable.sort(byUtf8)) {
    if (LONE_SURROGATE.test(key)) {
      throw new TrajectoryError(
        `The object key ${JSON.stringify(key)} at ${path} contains an unpaired UTF-16 surrogate, which is not valid UTF-8 and would encode to the replacement character. Two objects with different keys would then hash to one trajectory id. Repair the key before appending the step.`,
        'unencodable',
      );
    }
    out[key] = walk(record[key], `${path}.${key}`, depth + 1, stack);
  }
  stack.delete(obj);
  return Object.freeze(out);
}

/**
 * Encode a normalised value as a self-delimiting byte string.
 *
 * Every production carries its own length or its own terminator, so no two
 * distinct values can produce the same output. That property — and not the
 * choice of tag letters — is the whole point: a separator-joined encoding lets
 * a value containing the separator impersonate a different structure.
 */
export function encode(value: Json): string {
  if (value === null) return 'z';
  if (typeof value === 'boolean') return value ? 't' : 'f';
  if (typeof value === 'number') {
    // -0 and 0 compare equal everywhere in JavaScript and no caller means them
    // to be different states, so they are folded rather than refused.
    return `n${Object.is(value, -0) ? '0' : String(value)};`;
  }
  if (typeof value === 'string') return `s${Buffer.byteLength(value, 'utf8')}:${value}`;
  if (Array.isArray(value)) {
    let out = `a${value.length}:`;
    for (const item of value) out += encode(item);
    return out;
  }
  const keys = Object.keys(value);
  let out = `o${keys.length}:`;
  for (const key of keys) {
    // normalize() guarantees every enumerable own key holds a defined Json.
    out += encode(key) + encode(value[key] as Json);
  }
  return out;
}

export function digest(value: Json): string {
  return createHash('sha256').update(encode(value), 'utf8').digest('hex');
}

/** First twelve hex characters, for error messages and logs. */
export function shortId(id: string): string {
  return id.slice(0, 12);
}

/**
 * Derive a node id from its parents and its identity fields.
 *
 * Parent order is part of the id. It has to be: projection walks parents in
 * declared order, so two merges that list the same parents in different orders
 * project to different step sequences. Erasing the order from the id would
 * give one id two legitimate projections, which breaks determinism far more
 * badly than an extra node ever could.
 */
export function computeNodeId(
  parents: readonly string[],
  identity: Readonly<Record<string, Json>>,
): { id: string; encoded: string } {
  const encoded = encode(
    normalize({ v: FORMAT_VERSION, parents: [...parents], identity }, 'node'),
  );
  return { id: createHash('sha256').update(encoded, 'utf8').digest('hex'), encoded };
}

/**
 * Which step fields are part of the trajectory id and which are carried along
 * beside it. There is no default and no wildcard: a field the scope does not
 * name is an error, not a guess.
 */
export interface Scope {
  /** Fields that determine the id. Required on every step. */
  readonly identity: readonly string[];
  /** Fields recorded verbatim and excluded from the id. Optional per step. */
  readonly incidental: readonly string[];
}

export interface CompiledScope {
  readonly identity: ReadonlySet<string>;
  readonly incidental: ReadonlySet<string>;
  readonly source: Scope;
}

export function compileScope(scope: Scope): CompiledScope {
  if (!Array.isArray(scope.identity) || !Array.isArray(scope.incidental)) {
    throw new TrajectoryError(
      `A scope must have an "identity" array and an "incidental" array, both present even when one is empty. The scope is the only record of which fields were considered, so an implicit empty list would let a whole category of fields go unreviewed. Pass { identity: [...], incidental: [...] }.`,
      'badScope',
    );
  }

  if (scope.identity.length === 0) {
    throw new TrajectoryError(
      `The scope declares no identity fields, so every step in the log would hash to the same trajectory id regardless of what the agent actually did. Name at least the fields that decide what happens next — typically the model id, the tool schema version, and the step's own input.`,
      'badScope',
    );
  }

  const identity = new Set<string>();
  const incidental = new Set<string>();

  for (const [list, target, name] of [
    [scope.identity, identity, 'identity'],
    [scope.incidental, incidental, 'incidental'],
  ] as const) {
    for (const field of list) {
      if (typeof field !== 'string' || field.length === 0) {
        throw new TrajectoryError(
          `The scope's ${name} list contains ${JSON.stringify(field)}, which is not a usable field name. Field names are matched against the keys of each step's fields object, so an empty or non-string entry can never match anything and would leave a real field unclassified. Remove it or replace it with the field name you meant.`,
          'badScope',
        );
      }
      if (target.has(field)) {
        throw new TrajectoryError(
          `The scope lists "${field}" twice in ${name}. A duplicate is usually a merge artefact hiding the fact that one of the two was meant to be in the other list, so it is refused rather than deduplicated. List each field exactly once.`,
          'badScope',
        );
      }
      target.add(field);
    }
  }

  for (const field of identity) {
    if (incidental.has(field)) {
      throw new TrajectoryError(
        `The scope lists "${field}" as both identity and incidental, and those mean opposite things: identity fields decide the trajectory id, incidental fields are deliberately kept out of it. There is no order of precedence that would be safe to assume here, because guessing identity forks every branch that varies the field and guessing incidental merges two different states onto one node. Decide which one "${field}" is and list it once.`,
        'badScope',
      );
    }
  }

  return { identity, incidental, source: { identity: [...identity], incidental: [...incidental] } };
}

export interface SplitFields {
  readonly identity: Record<string, Json>;
  readonly incidental: Record<string, Json>;
}

/**
 * Partition one step's fields, refusing anything the scope does not classify.
 *
 * This is where the module declines to guess. Both guesses are destructive and
 * neither is detectable after the fact, so an unclassified field stops the
 * append instead of being quietly assigned.
 */
export function splitFields(
  fields: Readonly<Record<string, unknown>>,
  scope: CompiledScope,
): SplitFields {
  const identity: Record<string, Json> = {};
  const incidental: Record<string, Json> = {};

  for (const key of Object.keys(fields).sort(byUtf8)) {
    if (scope.identity.has(key)) {
      identity[key] = normalize(fields[key], `fields.${key}`);
    } else if (scope.incidental.has(key)) {
      incidental[key] = normalize(fields[key], `fields.${key}`);
    } else {
      throw new TrajectoryError(
        `Step field "${key}" is not classified by the scope, so this log cannot tell whether it belongs in the trajectory id. Guessing is destructive in both directions and silent in both: treating it as identity forks the DAG on every value it takes, so no two branches share a cached prefix, while treating it as incidental merges two genuinely different states onto one node, so replay returns the wrong step and blame points at the wrong ancestor. Add "${key}" to scope.identity if changing it changes what the agent would do next, or to scope.incidental if it does not — wall-clock timestamps and provider request ids belong in scope.incidental, model ids and tool schema versions belong in scope.identity.`,
        'unclassifiedField',
      );
    }
  }

  for (const key of scope.identity) {
    if (!(key in identity)) {
      throw new TrajectoryError(
        `This step is missing identity field "${key}", which the scope requires on every step. An absent identity field is indistinguishable from one that was dropped by a bug, so allowing it would let a step that forgot to record its model id hash to the same trajectory id as a step recorded under a different model. Supply "${key}" on this step — null is a legitimate value — or move it to scope.incidental if it is genuinely not always present.`,
        'missingIdentityField',
      );
    }
  }

  return { identity, incidental };
}
