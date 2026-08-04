import { describe, expect, it } from 'vitest';
import {
  type Json,
  FORMAT_VERSION,
  TrajectoryError,
  compileScope,
  computeNodeId,
  digest,
  encode,
  normalize,
} from '../src/index.js';

/** Id of a value under this module's canonical encoding. */
const idOf = (value: unknown): string => digest(normalize(value));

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

describe('canonical encoding: things that must NOT fork', () => {
  it('key order does not change the id, though it changes JSON.stringify', () => {
    expect(JSON.stringify({ a: 1, b: 2 })).not.toBe(JSON.stringify({ b: 2, a: 1 }));
    expect(idOf({ a: 1, b: 2 })).toBe(idOf({ b: 2, a: 1 }));
  });

  it('nested key order does not change the id either', () => {
    expect(idOf({ outer: { a: 1, b: [{ x: 1, y: 2 }] } })).toBe(
      idOf({ outer: { b: [{ y: 2, x: 1 }], a: 1 } }),
    );
  });

  it('-0 and 0 are the same state', () => {
    expect(idOf(-0)).toBe(idOf(0));
    expect(idOf({ t: -0 })).toBe(idOf({ t: 0 }));
  });

  it('a deep copy is taken, so mutating the input afterwards cannot change what was hashed', () => {
    const input: Record<string, unknown> = { tool: { name: 'search' } };
    const before = idOf(input);
    (input['tool'] as Record<string, unknown>)['name'] = 'write';
    expect(idOf({ tool: { name: 'search' } })).toBe(before);
  });

  it('normalized values are frozen, so a consumer cannot corrupt them in place', () => {
    const value = normalize({ a: { b: 1 } }) as { a: { b: number } };
    expect(Object.isFrozen(value)).toBe(true);
    expect(Object.isFrozen(value.a)).toBe(true);
  });
});

describe('canonical encoding: things that must NOT collide', () => {
  it('a string and a number with the same text are different states', () => {
    expect(String(1)).toBe(String('1'));
    expect(idOf(1)).not.toBe(idOf('1'));
  });

  it('null, "null", false and 0 are four different states', () => {
    const ids = new Set([idOf(null), idOf('null'), idOf(false), idOf(0)]);
    expect(ids.size).toBe(4);
  });

  it('a separator in a value cannot impersonate a key boundary', () => {
    const naive = (o: Record<string, string>) =>
      Object.entries(o)
        .map(([k, v]) => `${k}|${v}`)
        .join('|');
    expect(naive({ a: 'b|c' })).toBe(naive({ 'a|b': 'c' }));
    expect(idOf({ a: 'b|c' })).not.toBe(idOf({ 'a|b': 'c' }));
  });

  it('an array and the object with the same indices are different states', () => {
    const naive = (v: object) => Object.values(v).join(',');
    expect(naive(['a', 'b'])).toBe(naive({ 0: 'a', 1: 'b' }));
    expect(idOf(['a', 'b'])).not.toBe(idOf({ 0: 'a', 1: 'b' }));
  });

  it('a nested key and a dotted flat key are different states', () => {
    expect(idOf({ a: { b: 1 } })).not.toBe(idOf({ 'a.b': 1 }));
  });

  it('an empty key is not the same as no key', () => {
    expect(idOf({ '': 1 })).not.toBe(idOf({}));
  });

  it('adjacent strings cannot be re-split, because every string is length-prefixed', () => {
    expect(idOf(['ab', 'c'])).not.toBe(idOf(['a', 'bc']));
    expect(encode('ab')).toBe('s2:ab');
  });

  it('the length prefix counts UTF-8 bytes, not UTF-16 units', () => {
    expect(encode('é')).toBe('s2:é');
    expect(encode('😀')).toBe('s4:😀');
  });

  it('order matters inside an array', () => {
    expect(idOf(['a', 'b'])).not.toBe(idOf(['b', 'a']));
  });
});

describe('canonical encoding: values that are refused rather than guessed at', () => {
  it('refuses NaN, which JSON.stringify would turn into null', () => {
    expect(JSON.stringify({ x: NaN })).toBe(JSON.stringify({ x: null }));
    expect(codeOf(() => normalize({ x: NaN }))).toBe('unencodable');
    expect(messageOf(() => normalize({ x: NaN }))).toMatch(/same trajectory id as a step carrying no value/);
  });

  it('refuses Infinity and -Infinity for the same reason', () => {
    expect(codeOf(() => normalize(Infinity))).toBe('unencodable');
    expect(codeOf(() => normalize(-Infinity))).toBe('unencodable');
  });

  it('refuses undefined, which JSON.stringify would silently drop', () => {
    expect(JSON.stringify({ a: undefined, b: 1 })).toBe(JSON.stringify({ b: 1 }));
    expect(codeOf(() => normalize({ a: undefined, b: 1 }))).toBe('unencodable');
  });

  it('refuses a sparse array, where a hole is indistinguishable from undefined', () => {
    const sparse = [1];
    sparse[2] = 3;
    expect(codeOf(() => normalize(sparse))).toBe('unencodable');
  });

  it('refuses a Map, which every other Map also serialises to', () => {
    expect(JSON.stringify(new Map([['a', 1]]))).toBe(JSON.stringify({}));
    expect(codeOf(() => normalize(new Map([['a', 1]])))).toBe('unencodable');
  });

  it('refuses a Date, whose JSON form is a lossy string', () => {
    expect(codeOf(() => normalize(new Date(0)))).toBe('unencodable');
  });

  it('refuses a class instance', () => {
    class Step {
      name = 'search';
    }
    expect(codeOf(() => normalize(new Step()))).toBe('unencodable');
    expect(messageOf(() => normalize(new Step()))).toMatch(/not a plain object/);
  });

  it('accepts a null-prototype object, which carries no hidden behaviour', () => {
    const bare = Object.create(null) as Record<string, unknown>;
    bare['a'] = 1;
    expect(idOf(bare)).toBe(idOf({ a: 1 }));
  });

  it('refuses symbol-keyed properties, which the encoding cannot see', () => {
    const withSymbol: Record<string, unknown> = { a: 1 };
    (withSymbol as Record<symbol, unknown>)[Symbol('hidden')] = 2;
    expect(codeOf(() => normalize(withSymbol))).toBe('unencodable');
  });

  it('refuses non-enumerable own properties, which the encoding cannot see', () => {
    const hidden = { a: 1 };
    Object.defineProperty(hidden, 'b', { value: 2, enumerable: false });
    expect(codeOf(() => normalize(hidden))).toBe('unencodable');
  });

  it('refuses a bigint rather than choosing a text form for it', () => {
    expect(codeOf(() => normalize({ n: 1n }))).toBe('unencodable');
  });

  it('refuses a function value', () => {
    expect(codeOf(() => normalize({ f: () => 1 }))).toBe('unencodable');
  });

  it('refuses a lone surrogate, which encodes to the same bytes as U+FFFD', () => {
    expect(Buffer.from('\ud800', 'utf8').equals(Buffer.from('�', 'utf8'))).toBe(true);
    expect(codeOf(() => normalize('\ud800'))).toBe('unencodable');
    expect(codeOf(() => normalize({ '\udfff': 1 }))).toBe('unencodable');
  });

  it('accepts a correctly paired surrogate', () => {
    expect(() => normalize('😀')).not.toThrow();
  });

  it('refuses a reference cycle instead of looping forever', () => {
    const cyclic: Record<string, unknown> = { a: 1 };
    cyclic['self'] = cyclic;
    expect(codeOf(() => normalize(cyclic))).toBe('unencodable');
    expect(messageOf(() => normalize(cyclic))).toMatch(/reference cycle/);
  });

  it('refuses an object nested past the depth limit instead of overflowing the stack', () => {
    let deep: Json = 1;
    for (let i = 0; i < 200; i++) deep = { deep };
    expect(codeOf(() => normalize(deep))).toBe('unencodable');
  });

  it('allows the same object to appear twice as long as it is not an ancestor of itself', () => {
    const shared = { a: 1 };
    expect(() => normalize({ x: shared, y: shared })).not.toThrow();
  });
});

describe('the encoding is pinned, because changing it silently renames every node', () => {
  it('encodes a mixed structure exactly as recorded', () => {
    expect(encode(normalize({ b: [1, 'x'], a: null }))).toBe('o2:s1:azs1:ba2:n1;s1:x');
  });

  it('derives the documented id for a root node', () => {
    const { id, encoded } = computeNodeId([], { model: 'm', step: 's' });
    expect(encoded).toBe(
      'o3:s8:identityo2:s5:models1:ms4:steps1:ss7:parentsa0:s1:vs22:agent-trajectory-log/1',
    );
    expect(id).toBe('baf1ed06aa6d5605cad9d114afcb6f53e02df40d040bd240cf1698a8f1552579');
  });

  it('derives the documented id for a child, which commits to its parent', () => {
    const root = computeNodeId([], { model: 'm', step: 's' });
    expect(computeNodeId([root.id], { model: 'm', step: 't' }).id).toBe(
      'c23f96f22b3d382e7fcf2a318cbd1f0396ef0af033de2018448601f107a40078',
    );
  });

  it('bakes the format version into every id', () => {
    expect(computeNodeId([], { a: 1 }).encoded).toContain(FORMAT_VERSION);
  });
});

describe('scope compilation', () => {
  it('refuses an empty identity list, which would give every step one id', () => {
    expect(codeOf(() => compileScope({ identity: [], incidental: ['at'] }))).toBe('badScope');
  });

  it('refuses a field listed as both identity and incidental', () => {
    const code = codeOf(() => compileScope({ identity: ['model'], incidental: ['model'] }));
    expect(code).toBe('badScope');
  });

  it('explains why a field cannot be both', () => {
    expect(messageOf(() => compileScope({ identity: ['model'], incidental: ['model'] }))).toMatch(
      /forks every branch that varies the field and guessing incidental merges two different states/,
    );
  });

  it('refuses a duplicate inside one list rather than deduplicating it', () => {
    expect(codeOf(() => compileScope({ identity: ['model', 'model'], incidental: [] }))).toBe('badScope');
  });

  it('refuses an empty field name', () => {
    expect(codeOf(() => compileScope({ identity: ['model', ''], incidental: [] }))).toBe('badScope');
  });

  it('refuses a missing list rather than defaulting it to empty', () => {
    expect(codeOf(() => compileScope({ identity: ['model'] } as never))).toBe('badScope');
  });

  it('accepts a valid scope and reports it back verbatim', () => {
    const compiled = compileScope({ identity: ['model', 'step'], incidental: ['at'] });
    expect(compiled.source.identity).toEqual(['model', 'step']);
    expect(compiled.source.incidental).toEqual(['at']);
  });
});
