import { describe, expect, it } from 'vitest';
import {
  type Scope,
  TrajectoryError,
  TrajectoryLog,
  ancestors,
  commonAncestors,
  diagnoseScope,
  forkPoint,
  project,
} from '../src/index.js';

const CORRECT: Scope = {
  identity: ['step', 'input', 'model', 'toolSchemaVersion'],
  incidental: ['at', 'requestId'],
};

/** The mistake: wall-clock and provider request id left inside the trajectory id. */
const TOO_INCLUSIVE: Scope = {
  identity: ['step', 'input', 'model', 'toolSchemaVersion', 'at', 'requestId'],
  incidental: [],
};

const STEPS = [
  { step: 'plan', input: 'refund' },
  { step: 'search', input: 'policy' },
  { step: 'read', input: 'doc-1' },
  { step: 'draft', input: 'reply' },
  { step: 'send', input: 'reply' },
];

/** Same agent, same input, different wall-clock and different request ids. */
function runAgent(log: TrajectoryLog, runId: string, hour: string): string {
  let parent: string | undefined;
  STEPS.forEach((fields, i) => {
    const result = log.append({
      parents: parent === undefined ? [] : [parent],
      fields: {
        ...fields,
        model: 'claude-opus-4',
        toolSchemaVersion: 3,
        at: `2026-08-04T${hour}:00:0${i}.000Z`,
        requestId: `req_${runId}${i}aaaaa`,
      },
    });
    parent = result.id;
  });
  return parent as string;
}

function simpleLog(): TrajectoryLog {
  return new TrajectoryLog({ scope: { identity: ['n'], incidental: ['note'] } });
}

function codeOf(fn: () => unknown): string {
  try {
    fn();
  } catch (error) {
    if (error instanceof TrajectoryError) return error.code;
    throw error;
  }
  throw new Error('expected a TrajectoryError, but the call returned normally');
}

describe('the same work twice: what the scope decides', () => {
  it('shares every node when the scope excludes wall-clock and request ids', () => {
    const log = new TrajectoryLog({ scope: CORRECT });
    const first = runAgent(log, 'A', '10');
    const second = runAgent(log, 'B', '11');
    expect(second).toBe(first);
    expect(log.size).toBe(5);
    expect(log.appends).toBe(10);
    expect(log.heads()).toEqual([first]);
  });

  it('shares nothing at all when they are left in', () => {
    const log = new TrajectoryLog({ scope: TOO_INCLUSIVE });
    const first = runAgent(log, 'A', '10');
    const second = runAgent(log, 'B', '11');
    expect(second).not.toBe(first);
    expect(log.size).toBe(10);
    expect(log.roots().length).toBe(2);
  });

  it('leaves two identical runs with no fork point to report', () => {
    const log = new TrajectoryLog({ scope: TOO_INCLUSIVE });
    const first = runAgent(log, 'A', '10');
    const second = runAgent(log, 'B', '11');
    // Not "they diverged at step one" — they never met, which is the shape a
    // volatile identity field always produces.
    expect(codeOf(() => forkPoint(log, first, second))).toBe('noCommonAncestor');
  });

  it('rejoins mid-chain when a step differs only incidentally', () => {
    const log = new TrajectoryLog({ scope: CORRECT });
    const base = { model: 'claude-opus-4', toolSchemaVersion: 3 };
    const root = log.append({ fields: { ...base, step: 'plan', input: 'x', at: 't1', requestId: 'r1' } }).id;
    const left = log.append({
      parents: [root],
      fields: { ...base, step: 'search', input: 'y', at: 't2', requestId: 'r2' },
    });
    const right = log.append({
      parents: [root],
      fields: { ...base, step: 'search', input: 'y', at: 't9', requestId: 'r9' },
    });
    expect(right.id).toBe(left.id);
    expect(right.created).toBe(false);
    expect(log.size).toBe(2);
    expect(log.node(left.id).observations.length).toBe(2);
  });

  it('keeps the prefix shared up to a real decision', () => {
    const log = new TrajectoryLog({ scope: CORRECT });
    let parent = '';
    for (const fields of STEPS.slice(0, 2)) {
      parent = log.append({
        parents: parent === '' ? [] : [parent],
        fields: { ...fields, model: 'claude-opus-4', toolSchemaVersion: 3, at: 'x', requestId: 'y' },
      }).id;
    }
    const base = { model: 'claude-opus-4', toolSchemaVersion: 3, at: 'x', requestId: 'y' };
    const left = log.append({ parents: [parent], fields: { ...base, step: 'read', input: 'doc-1' } }).id;
    const right = log.append({ parents: [parent], fields: { ...base, step: 'read', input: 'doc-2' } }).id;

    expect(project(log, left).slice(0, 2)).toEqual(project(log, right).slice(0, 2));
    expect(forkPoint(log, left, right).base).toBe(parent);
  });
});

describe('deterministic projection', () => {
  it('emits a chain root first', () => {
    const log = simpleLog();
    const r = log.append({ fields: { n: 'r' } }).id;
    const a = log.append({ parents: [r], fields: { n: 'a' } }).id;
    const b = log.append({ parents: [a], fields: { n: 'b' } }).id;
    expect(project(log, b).map((s) => s.id)).toEqual([r, a, b]);
    expect(project(log, b).map((s) => s.index)).toEqual([0, 1, 2]);
  });

  it('walks a merge parent by parent, in declared order', () => {
    const log = simpleLog();
    const r = log.append({ fields: { n: 'r' } }).id;
    const a = log.append({ parents: [r], fields: { n: 'a' } }).id;
    const b = log.append({ parents: [r], fields: { n: 'b' } }).id;
    const m = log.append({ parents: [a, b], fields: { n: 'm' } }).id;
    const flipped = log.append({ parents: [b, a], fields: { n: 'm' } }).id;
    expect(project(log, m).map((s) => s.id)).toEqual([r, a, b, m]);
    expect(project(log, flipped).map((s) => s.id)).toEqual([r, b, a, flipped]);
  });

  it('emits a node reachable by two paths exactly once', () => {
    const log = simpleLog();
    const r = log.append({ fields: { n: 'r' } }).id;
    const a = log.append({ parents: [r], fields: { n: 'a' } }).id;
    const b = log.append({ parents: [r], fields: { n: 'b' } }).id;
    const m = log.append({ parents: [a, b], fields: { n: 'm' } }).id;
    const ids = project(log, m).map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it('does not depend on the order the steps were appended in', () => {
    const build = (rightFirst: boolean) => {
      const log = simpleLog();
      const r = log.append({ fields: { n: 'r' } }).id;
      const first = log.append({ parents: [r], fields: { n: rightFirst ? 'b' : 'a' } }).id;
      const second = log.append({ parents: [r], fields: { n: rightFirst ? 'a' : 'b' } }).id;
      const a = rightFirst ? second : first;
      const b = rightFirst ? first : second;
      return { log, m: log.append({ parents: [a, b], fields: { n: 'm' } }).id };
    };
    const forwards = build(false);
    const backwards = build(true);
    expect(forwards.m).toBe(backwards.m);
    expect(project(forwards.log, forwards.m)).toEqual(project(backwards.log, backwards.m));
  });

  it('does not depend on which incidental values happened to be observed first', () => {
    const one = simpleLog();
    const two = simpleLog();
    one.append({ fields: { n: 'r', note: 'first machine' } });
    const id = two.append({ fields: { n: 'r', note: 'second machine' } }).id;
    expect(project(one, id)).toEqual(project(two, id));
  });

  it('carries identity fields only, never incidental ones', () => {
    const log = simpleLog();
    const id = log.append({ fields: { n: 'r', note: 'ignore me' } }).id;
    const [projected] = project(log, id);
    expect(Object.keys(projected?.identity ?? {})).toEqual(['n']);
  });

  it('marks divergent nodes so a replay knows the outcome is not pinned', () => {
    const log = new TrajectoryLog({
      scope: { identity: ['n'], incidental: ['note'] },
      onDivergentOutcome: 'record',
    });
    const id = log.append({ fields: { n: 'r', note: 'a' }, outcome: 1 }).id;
    log.append({ fields: { n: 'r', note: 'b' }, outcome: 2 });
    expect(project(log, id)[0]?.divergent).toBe(true);
  });

  it('handles a chain far deeper than the call stack', () => {
    const log = simpleLog();
    let parent = '';
    for (let i = 0; i < 5000; i++) {
      parent = log.append({ parents: parent === '' ? [] : [parent], fields: { n: i } }).id;
    }
    const projected = project(log, parent);
    expect(projected.length).toBe(5000);
    expect(projected[0]?.identity['n']).toBe(0);
    expect(projected[4999]?.identity['n']).toBe(4999);
  });

  it('refuses to project from a head that is not in the log', () => {
    expect(codeOf(() => project(simpleLog(), 'a'.repeat(64)))).toBe('unknownNode');
  });

  it('reports ancestors including the node itself', () => {
    const log = simpleLog();
    const r = log.append({ fields: { n: 'r' } }).id;
    const a = log.append({ parents: [r], fields: { n: 'a' } }).id;
    expect([...ancestors(log, a)].sort()).toEqual([r, a].sort());
  });
});

describe('fork points and blame', () => {
  function forked() {
    const log = simpleLog();
    const r = log.append({ fields: { n: 'r' } }).id;
    const a = log.append({ parents: [r], fields: { n: 'a' } }).id;
    const b = log.append({ parents: [r], fields: { n: 'b' } }).id;
    return { log, r, a, b };
  }

  it('finds the shared base and both branches', () => {
    const { log, r, a, b } = forked();
    const fork = forkPoint(log, a, b);
    expect(fork.base).toBe(r);
    expect(fork.a).toEqual([a]);
    expect(fork.b).toEqual([b]);
    expect(fork.fastForward).toBe(false);
  });

  it('names the identity field the branches disagreed on', () => {
    const { log, a, b } = forked();
    expect(forkPoint(log, a, b).divergedOn).toEqual([{ field: 'n', a: 'a', b: 'b' }]);
  });

  it('reports a fast-forward when one head is an ancestor of the other', () => {
    const { log, r, a } = forked();
    const fork = forkPoint(log, r, a);
    expect(fork.base).toBe(r);
    expect(fork.a).toEqual([]);
    expect(fork.b).toEqual([a]);
    expect(fork.fastForward).toBe(true);
    expect(fork.divergedOn).toEqual([]);
  });

  it('treats a head against itself as a fast-forward with no divergence', () => {
    const { log, a } = forked();
    expect(forkPoint(log, a, a)).toMatchObject({ base: a, a: [], b: [], fastForward: true });
  });

  it('refuses two heads with no shared ancestor', () => {
    const log = simpleLog();
    const a = log.append({ fields: { n: 'a' } }).id;
    const b = log.append({ fields: { n: 'b' } }).id;
    expect(codeOf(() => forkPoint(log, a, b))).toBe('noCommonAncestor');
  });

  it('refuses to pick between several maximal common ancestors', () => {
    const log = simpleLog();
    const r1 = log.append({ fields: { n: 'r1' } }).id;
    const r2 = log.append({ fields: { n: 'r2' } }).id;
    const m1 = log.append({ parents: [r1, r2], fields: { n: 'm1' } }).id;
    const m2 = log.append({ parents: [r1, r2], fields: { n: 'm2' } }).id;
    expect(codeOf(() => forkPoint(log, m1, m2))).toBe('ambiguousForkPoint');
    expect(commonAncestors(log, m1, m2)).toEqual([r1, r2].sort());
  });

  it('reports a single common ancestor for a plain fork', () => {
    const { log, r, a, b } = forked();
    expect(commonAncestors(log, a, b)).toEqual([r]);
  });

  it('refuses a head it does not have', () => {
    const { log, a } = forked();
    expect(codeOf(() => forkPoint(log, a, 'b'.repeat(64)))).toBe('unknownNode');
  });
});

describe('diagnosing a scope that is too inclusive', () => {
  function twoRuns(scope: Scope): TrajectoryLog {
    const log = new TrajectoryLog({ scope });
    runAgent(log, 'A', '10');
    runAgent(log, 'B', '11');
    return log;
  }

  it('names the timestamp and the request id as suspects', () => {
    const diagnosis = diagnoseScope(twoRuns(TOO_INCLUSIVE));
    expect(diagnosis.totalNodes).toBe(10);
    expect([...diagnosis.suspects].sort()).toEqual(['at', 'requestId']);
  });

  it('reports how many nodes would survive if both were excluded', () => {
    const diagnosis = diagnoseScope(twoRuns(TOO_INCLUSIVE));
    expect(diagnosis.nodesIfSuspectsExcluded).toBe(5);
  });

  it('shows that removing only one of two volatile fields collapses nothing', () => {
    const diagnosis = diagnoseScope(twoRuns(TOO_INCLUSIVE));
    const at = diagnosis.fields.find((f) => f.field === 'at');
    expect(at?.nodesIfExcluded).toBe(10);
    expect(at?.nodesCollapsed).toBe(0);
  });

  it('shows the full collapse when only one volatile field is in the identity set', () => {
    const diagnosis = diagnoseScope(
      twoRuns({
        identity: ['step', 'input', 'model', 'toolSchemaVersion', 'at'],
        incidental: ['requestId'],
      }),
    );
    const at = diagnosis.fields.find((f) => f.field === 'at');
    expect(at?.suspectedVolatile).toBe(true);
    expect(at?.confidence).toBe('high');
    expect(at?.nodesIfExcluded).toBe(5);
    expect(at?.nodesCollapsed).toBe(5);
  });

  it('recognises an ISO-8601 timestamp by its shape', () => {
    const diagnosis = diagnoseScope(twoRuns(TOO_INCLUSIVE));
    expect(diagnosis.fields.find((f) => f.field === 'at')?.reason).toMatch(/ISO-8601 timestamp/);
  });

  it('recognises an opaque provider id by its shape', () => {
    const diagnosis = diagnoseScope(twoRuns(TOO_INCLUSIVE));
    const requestId = diagnosis.fields.find((f) => f.field === 'requestId');
    expect(requestId?.confidence).toBe('high');
    expect(requestId?.reason).toMatch(/opaque provider id/);
  });

  it('recognises a UUID', () => {
    const log = new TrajectoryLog({ scope: { identity: ['n', 'traceId'], incidental: [] } });
    for (let i = 0; i < 4; i++) {
      log.append({ fields: { n: 'same', traceId: `8f14e45f-ceea-467a-9a36-dcc902b0000${i}` } });
    }
    expect(diagnoseScope(log).fields.find((f) => f.field === 'traceId')?.reason).toMatch(/a UUID/);
  });

  it('recognises epoch milliseconds', () => {
    const log = new TrajectoryLog({ scope: { identity: ['n', 'ms'], incidental: [] } });
    for (let i = 0; i < 4; i++) log.append({ fields: { n: 'same', ms: 1_770_000_000_000 + i } });
    const ms = diagnoseScope(log).fields.find((f) => f.field === 'ms');
    expect(ms?.reason).toMatch(/Unix timestamp in milliseconds/);
  });

  it('leaves the model id alone, because it repeats', () => {
    const diagnosis = diagnoseScope(twoRuns(TOO_INCLUSIVE));
    const model = diagnosis.fields.find((f) => f.field === 'model');
    expect(model?.suspectedVolatile).toBe(false);
    expect(model?.distinctValues).toBe(1);
  });

  it('leaves the tool schema version alone', () => {
    const diagnosis = diagnoseScope(twoRuns(TOO_INCLUSIVE));
    expect(diagnosis.fields.find((f) => f.field === 'toolSchemaVersion')?.confidence).toBe('none');
  });

  it('does not flag a step name that never repeats, which is the dangerous false positive', () => {
    const log = new TrajectoryLog({ scope: CORRECT });
    runAgent(log, 'A', '10');
    const diagnosis = diagnoseScope(log);
    const stepField = diagnosis.fields.find((f) => f.field === 'step');
    expect(stepField?.distinctValues).toBe(5);
    expect(stepField?.nodes).toBe(5);
    expect(stepField?.suspectedVolatile).toBe(false);
    expect(stepField?.reason).toMatch(/left alone/);
  });

  it('finds nothing to complain about in a correct scope', () => {
    const diagnosis = diagnoseScope(twoRuns(CORRECT));
    expect(diagnosis.suspects).toEqual([]);
    expect(diagnosis.totalNodes).toBe(5);
    expect(diagnosis.nodesIfSuspectsExcluded).toBe(5);
  });

  it('needs at least three observations before calling a field volatile', () => {
    const log = new TrajectoryLog({ scope: { identity: ['n', 'at'], incidental: [] } });
    log.append({ fields: { n: 'a', at: '2026-08-04T10:00:00.000Z' } });
    log.append({ fields: { n: 'b', at: '2026-08-04T10:00:01.000Z' } });
    expect(diagnoseScope(log).suspects).toEqual([]);
  });
});
