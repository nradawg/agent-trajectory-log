import { describe, expect, it } from 'vitest';
import { type LogSnapshot, type Scope, TrajectoryError, TrajectoryLog } from '../src/index.js';

const SCOPE: Scope = {
  identity: ['step', 'input', 'model', 'toolSchemaVersion'],
  incidental: ['at', 'requestId'],
};

function makeLog(scope: Scope = SCOPE, onDivergentOutcome?: 'error' | 'record'): TrajectoryLog {
  return new TrajectoryLog(onDivergentOutcome ? { scope, onDivergentOutcome } : { scope });
}

/** A step with every identity field filled in, so tests can vary one at a time. */
function step(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    step: 'search',
    input: 'refund policy',
    model: 'claude-opus-4',
    toolSchemaVersion: 3,
    at: '2026-08-04T10:00:00.000Z',
    requestId: 'req_aaaaaaaa',
    ...overrides,
  };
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

function messageOf(fn: () => unknown): string {
  try {
    fn();
  } catch (error) {
    return (error as Error).message;
  }
  throw new Error('expected a throw, but the call returned normally');
}

describe('the scope refuses to guess', () => {
  it('refuses a field it does not classify', () => {
    const log = makeLog();
    expect(codeOf(() => log.append({ fields: step({ temperature: 0.7 }) }))).toBe('unclassifiedField');
  });

  it('names the field and both consequences of guessing', () => {
    const log = makeLog();
    const message = messageOf(() => log.append({ fields: step({ seed: 42 }) }));
    expect(message).toMatch(/"seed"/);
    expect(message).toMatch(/forks the DAG on every value it takes/);
    expect(message).toMatch(/merges two genuinely different states onto one node/);
  });

  it('refuses a step that omits a declared identity field', () => {
    const log = makeLog();
    const fields = step();
    delete fields['model'];
    expect(codeOf(() => log.append({ fields }))).toBe('missingIdentityField');
  });

  it('accepts null as a value for a required identity field', () => {
    const log = makeLog();
    expect(() => log.append({ fields: step({ input: null }) })).not.toThrow();
  });

  it('allows an incidental field to be absent', () => {
    const log = makeLog();
    const fields = step();
    delete fields['requestId'];
    expect(() => log.append({ fields })).not.toThrow();
  });

  it('leaves the log untouched when an append is refused', () => {
    const log = makeLog();
    log.append({ fields: step() });
    expect(() => log.append({ fields: step({ nonce: 1 }) })).toThrow();
    expect(log.size).toBe(1);
    expect(log.appends).toBe(1);
  });
});

describe('content addressing and dedupe', () => {
  it('gives the same id to two steps that differ only in incidental fields', () => {
    const log = makeLog();
    const first = log.append({ fields: step({ at: '2026-08-04T10:00:00.000Z', requestId: 'req_aaaaaaaa' }) });
    const second = log.append({ fields: step({ at: '2026-09-01T23:59:59.000Z', requestId: 'req_bbbbbbbb' }) });
    expect(second.id).toBe(first.id);
    expect(second.created).toBe(false);
    expect(log.size).toBe(1);
    expect(log.appends).toBe(2);
  });

  it('forks on any identity field, including the tool schema version', () => {
    const log = makeLog();
    const a = log.append({ fields: step() });
    const b = log.append({ fields: step({ toolSchemaVersion: 4 }) });
    expect(b.id).not.toBe(a.id);
    expect(log.size).toBe(2);
  });

  it('forks on the model id', () => {
    const log = makeLog();
    const a = log.append({ fields: step() });
    const b = log.append({ fields: step({ model: 'claude-sonnet-4' }) });
    expect(b.id).not.toBe(a.id);
  });

  it('gives the same fields under different parents different ids', () => {
    const log = makeLog();
    const root = log.append({ fields: step({ step: 'plan' }) });
    const other = log.append({ fields: step({ step: 'plan', input: 'other' }) });
    const a = log.append({ parents: [root.id], fields: step() });
    const b = log.append({ parents: [other.id], fields: step() });
    expect(a.id).not.toBe(b.id);
  });

  it('keeps every observation of a deduplicated node', () => {
    const log = makeLog();
    const { id } = log.append({ fields: step({ requestId: 'req_aaaaaaaa' }) });
    log.append({ fields: step({ requestId: 'req_bbbbbbbb' }) });
    const observations = log.node(id).observations;
    expect(observations.length).toBe(2);
    expect(observations.map((o) => o.fields['requestId'])).toEqual(['req_aaaaaaaa', 'req_bbbbbbbb']);
  });

  it('does not expose incidental fields on the node itself, only on observations', () => {
    const log = makeLog();
    const { id } = log.append({ fields: step() });
    expect(Object.keys(log.node(id).identity).sort()).toEqual([
      'input',
      'model',
      'step',
      'toolSchemaVersion',
    ]);
  });

  it('is insensitive to the order fields are written in', () => {
    const log = makeLog();
    const a = log.append({ fields: { step: 's', input: 'i', model: 'm', toolSchemaVersion: 1 } });
    const b = log.append({ fields: { toolSchemaVersion: 1, model: 'm', input: 'i', step: 's' } });
    expect(b.id).toBe(a.id);
  });
});

describe('parents', () => {
  it('refuses a parent that is not in the log', () => {
    const log = makeLog();
    expect(codeOf(() => log.append({ parents: ['0'.repeat(64)], fields: step() }))).toBe('unknownParent');
  });

  it('refuses a repeated parent rather than deduplicating it', () => {
    const log = makeLog();
    const root = log.append({ fields: step({ step: 'plan' }) });
    expect(codeOf(() => log.append({ parents: [root.id, root.id], fields: step() }))).toBe('duplicateParent');
  });

  it('treats parent order as part of the id, because projection order depends on it', () => {
    const log = makeLog();
    const a = log.append({ fields: step({ step: 'a' }) });
    const b = log.append({ fields: step({ step: 'b' }) });
    const ab = log.append({ parents: [a.id, b.id], fields: step({ step: 'merge' }) });
    const ba = log.append({ parents: [b.id, a.id], fields: step({ step: 'merge' }) });
    expect(ab.id).not.toBe(ba.id);
  });

  it('reports roots, heads and children', () => {
    const log = makeLog();
    const root = log.append({ fields: step({ step: 'plan' }) });
    const left = log.append({ parents: [root.id], fields: step({ step: 'left' }) });
    const right = log.append({ parents: [root.id], fields: step({ step: 'right' }) });
    expect(log.roots()).toEqual([root.id]);
    expect(log.heads()).toEqual([left.id, right.id].sort());
    expect(log.children(root.id)).toEqual([left.id, right.id].sort());
    expect(log.children(left.id)).toEqual([]);
  });

  it('refuses to describe a node it does not have', () => {
    const log = makeLog();
    expect(codeOf(() => log.node('f'.repeat(64)))).toBe('unknownNode');
  });
});

describe('outcome divergence: the scope being too exclusive, caught at the append', () => {
  const looseScope: Scope = { identity: ['step'], incidental: ['model', 'at'] };

  it('refuses when one node produces two different outcomes', () => {
    const log = makeLog(looseScope);
    log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: { text: 'yes' } });
    const code = codeOf(() =>
      log.append({ fields: { step: 'ask', model: 'sonnet', at: 'b' }, outcome: { text: 'no' } }),
    );
    expect(code).toBe('scopeTooExclusive');
  });

  it('names the incidental fields that differed as the suspects', () => {
    const log = makeLog(looseScope);
    log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: 'yes' });
    const message = messageOf(() =>
      log.append({ fields: { step: 'ask', model: 'sonnet', at: 'a' }, outcome: 'no' }),
    );
    expect(message).toMatch(/"model"/);
    expect(message).not.toMatch(/"at"/);
    expect(message).toMatch(/the scope is too exclusive/);
  });

  it('says so plainly when nothing in the record differs at all', () => {
    const log = makeLog(looseScope);
    log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: 'yes' });
    const message = messageOf(() =>
      log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: 'no' }),
    );
    expect(message).toMatch(/No incidental field differs/);
  });

  it('goes away once the deciding field is moved into the identity set', () => {
    const fixed = makeLog({ identity: ['step', 'model'], incidental: ['at'] });
    fixed.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: 'yes' });
    fixed.append({ fields: { step: 'ask', model: 'sonnet', at: 'b' }, outcome: 'no' });
    expect(fixed.size).toBe(2);
  });

  it('accepts identical outcomes from the same node', () => {
    const log = makeLog(looseScope);
    log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: { text: 'yes' } });
    expect(() =>
      log.append({ fields: { step: 'ask', model: 'opus', at: 'b' }, outcome: { text: 'yes' } }),
    ).not.toThrow();
  });

  it('compares outcomes canonically, so key order alone is not a divergence', () => {
    const log = makeLog(looseScope);
    log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: { a: 1, b: 2 } });
    expect(() =>
      log.append({ fields: { step: 'ask', model: 'opus', at: 'b' }, outcome: { b: 2, a: 1 } }),
    ).not.toThrow();
  });

  it('records an outcome supplied later against a node that had none', () => {
    const log = makeLog(looseScope);
    const { id } = log.append({ fields: { step: 'ask', model: 'opus', at: 'a' } });
    log.append({ fields: { step: 'ask', model: 'opus', at: 'b' }, outcome: 'yes' });
    expect(log.node(id).observations.length).toBe(2);
    expect(log.divergentNodes()).toEqual([]);
  });

  it('distinguishes an outcome of null from no outcome at all', () => {
    const log = makeLog(looseScope);
    log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: null });
    expect(codeOf(() => log.append({ fields: { step: 'ask', model: 'opus', at: 'b' }, outcome: 0 }))).toBe(
      'scopeTooExclusive',
    );
  });

  it('marks the node divergent instead of throwing in record mode', () => {
    const log = makeLog(looseScope, 'record');
    const { id } = log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: 'yes' });
    log.append({ fields: { step: 'ask', model: 'opus', at: 'b' }, outcome: 'no' });
    expect(log.node(id).divergent).toBe(true);
    expect(log.divergentNodes()).toEqual([id]);
    expect(log.node(id).observations.map((o) => o.outcome)).toEqual(['yes', 'no']);
  });

  it('leaves the log unchanged when a divergent append is refused', () => {
    const log = makeLog(looseScope);
    const { id } = log.append({ fields: { step: 'ask', model: 'opus', at: 'a' }, outcome: 'yes' });
    expect(() => log.append({ fields: { step: 'ask', model: 'x', at: 'b' }, outcome: 'no' })).toThrow();
    expect(log.node(id).observations.length).toBe(1);
    expect(log.appends).toBe(1);
  });
});

describe('snapshots', () => {
  function twoStepLog(): TrajectoryLog {
    const log = makeLog();
    const root = log.append({ fields: step({ step: 'plan' }), outcome: 'planned' });
    log.append({ parents: [root.id], fields: step({ step: 'search' }), outcome: 'found' });
    return log;
  }

  it('round-trips through JSON with identical ids', () => {
    const log = twoStepLog();
    const restored = TrajectoryLog.from(JSON.parse(JSON.stringify(log)) as LogSnapshot);
    expect(restored.heads()).toEqual(log.heads());
    expect(restored.roots()).toEqual(log.roots());
    expect(restored.size).toBe(log.size);
  });

  it('preserves every observation, including the incidental fields', () => {
    const log = makeLog();
    const { id } = log.append({ fields: step({ requestId: 'req_aaaaaaaa' }) });
    log.append({ fields: step({ requestId: 'req_bbbbbbbb' }) });
    const restored = TrajectoryLog.from(JSON.parse(JSON.stringify(log)) as LogSnapshot);
    expect(restored.node(id).observations.map((o) => o.fields['requestId'])).toEqual([
      'req_aaaaaaaa',
      'req_bbbbbbbb',
    ]);
  });

  it('refuses a snapshot written under a different format version', () => {
    const snapshot = JSON.parse(JSON.stringify(twoStepLog())) as LogSnapshot;
    expect(codeOf(() => TrajectoryLog.from({ ...snapshot, format: 'agent-trajectory-log/0' }))).toBe(
      'badSnapshot',
    );
  });

  it('refuses a snapshot with no scope, which cannot be defaulted', () => {
    const snapshot = JSON.parse(JSON.stringify(twoStepLog())) as LogSnapshot;
    expect(codeOf(() => TrajectoryLog.from({ ...snapshot, scope: undefined as never }))).toBe('badSnapshot');
  });

  it('refuses a malformed entry and says which one', () => {
    const snapshot = JSON.parse(JSON.stringify(twoStepLog())) as LogSnapshot;
    const entries = [...snapshot.entries];
    entries[1] = { parents: [] } as never;
    expect(messageOf(() => TrajectoryLog.from({ ...snapshot, entries }))).toMatch(/entry 1/);
  });

  it('detects a tampered field, because the child no longer resolves its parent', () => {
    const snapshot = JSON.parse(JSON.stringify(twoStepLog())) as LogSnapshot;
    const entries = JSON.parse(JSON.stringify(snapshot.entries)) as Record<string, unknown>[];
    (entries[0] as { fields: Record<string, unknown> }).fields['input'] = 'tampered';
    const code = codeOf(() => TrajectoryLog.from({ ...snapshot, entries } as LogSnapshot));
    expect(code).toBe('unknownParent');
    expect(messageOf(() => TrajectoryLog.from({ ...snapshot, entries } as LogSnapshot))).toMatch(/entry 1/);
  });

  it('re-runs the divergence check on load, so record mode cannot launder a bad scope', () => {
    const loose: Scope = { identity: ['step'], incidental: ['model'] };
    const recorded = new TrajectoryLog({ scope: loose, onDivergentOutcome: 'record' });
    recorded.append({ fields: { step: 'ask', model: 'opus' }, outcome: 'yes' });
    recorded.append({ fields: { step: 'ask', model: 'sonnet' }, outcome: 'no' });
    const snapshot = JSON.parse(JSON.stringify(recorded)) as LogSnapshot;
    expect(codeOf(() => TrajectoryLog.from(snapshot))).toBe('scopeTooExclusive');
    expect(() => TrajectoryLog.from(snapshot, { onDivergentOutcome: 'record' })).not.toThrow();
  });

  it('verifies a reloaded log', () => {
    const restored = TrajectoryLog.from(JSON.parse(JSON.stringify(twoStepLog())) as LogSnapshot);
    expect(() => restored.verify()).not.toThrow();
  });
});
