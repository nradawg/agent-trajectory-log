import { describe, expect, it } from 'vitest';
import {
  type Scope,
  TRANSCRIPT_SCOPE,
  TrajectoryError,
  TrajectoryLog,
  appendTranscript,
  forkPoint,
  project,
} from '../src/index.js';

const SCOPE: Scope = {
  identity: [...TRANSCRIPT_SCOPE.identity, 'model'],
  incidental: [...TRANSCRIPT_SCOPE.incidental, 'at'],
};

function makeLog(scope: Scope = TRANSCRIPT_SCOPE): TrajectoryLog {
  return new TrajectoryLog({ scope });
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

/** One Anthropic run: a question, two parallel tool calls, their results, an answer. */
function anthropicRun(tag: string, overrides: { city?: string; swapResults?: boolean; answer?: string } = {}): unknown[] {
  const weather = { type: 'tool_result', tool_use_id: `toolu_${tag}_w`, content: '14C, rain' };
  const time = { type: 'tool_result', tool_use_id: `toolu_${tag}_t`, content: [{ type: 'text', text: '09:30' }] };
  return [
    { role: 'user', content: 'What should I wear in Oslo right now?' },
    {
      id: `msg_${tag}`,
      type: 'message',
      role: 'assistant',
      model: 'claude-opus-4',
      stop_reason: 'tool_use',
      usage: { input_tokens: 31, output_tokens: tag.length },
      content: [
        { type: 'text', text: 'Checking.' },
        { type: 'tool_use', id: `toolu_${tag}_w`, name: 'get_weather', input: { city: overrides.city ?? 'Oslo', units: 'c' } },
        { type: 'tool_use', id: `toolu_${tag}_t`, name: 'get_time', input: { city: 'Oslo' } },
      ],
    },
    { role: 'user', content: overrides.swapResults ? [time, weather] : [weather, time] },
    { role: 'assistant', content: overrides.answer ?? 'A raincoat.' },
  ];
}

/** The same shape of run as OpenAI Chat Completions sends it. */
function openaiRun(tag: string, args = '{"city":"Oslo","units":"c"}'): unknown[] {
  return [
    { role: 'user', content: 'What should I wear in Oslo right now?' },
    {
      role: 'assistant',
      content: null,
      refusal: null,
      tool_calls: [
        { id: `call_${tag}_w`, type: 'function', function: { name: 'get_weather', arguments: args } },
        { id: `call_${tag}_t`, type: 'function', function: { name: 'get_time', arguments: '{"city":"Oslo"}' } },
      ],
    },
    { role: 'tool', tool_call_id: `call_${tag}_w`, content: '14C, rain' },
    { role: 'tool', tool_call_id: `call_${tag}_t`, content: '09:30' },
    { role: 'assistant', content: 'A raincoat.' },
  ];
}

describe('transcripts: provider call ids must NOT fork', () => {
  it('lands two Anthropic runs with different tool_use ids on the same nodes', () => {
    const log = makeLog();
    const monday = appendTranscript(log, anthropicRun('monday'));
    const tuesday = appendTranscript(log, anthropicRun('tuesdayyy'));

    expect(monday.created).toBe(4);
    expect(tuesday.created).toBe(0);
    expect(tuesday.ids).toEqual(monday.ids);
    expect(log.size).toBe(4);
    expect(log.roots()).toHaveLength(1);
  });

  it('lands two OpenAI runs with different tool_call ids on the same nodes', () => {
    const log = makeLog();
    const first = appendTranscript(log, openaiRun('a'));
    const second = appendTranscript(log, openaiRun('b'));

    expect(first.created).toBe(5);
    expect(second.created).toBe(0);
    expect(second.head).toBe(first.head);
  });

  it('does not fork on the key order of an OpenAI arguments string', () => {
    const log = makeLog();
    const first = appendTranscript(log, openaiRun('a', '{"city":"Oslo","units":"c"}'));
    const second = appendTranscript(log, openaiRun('b', '{ "units": "c", "city": "Oslo" }'));
    expect(second.head).toBe(first.head);
  });

  it('lands OpenAI Responses items on the same nodes across call_ids, and on the Chat Completions result', () => {
    const run = (tag: string): unknown[] => [
      { role: 'user', content: 'weather?' },
      { type: 'function_call', id: `fc_${tag}`, call_id: `call_${tag}`, name: 'get_weather', arguments: '{"city":"Oslo"}', status: 'completed' },
      { type: 'function_call_output', call_id: `call_${tag}`, output: '14C, rain' },
    ];
    const log = makeLog();
    const first = appendTranscript(log, run('a'));
    const second = appendTranscript(log, run('b'));
    expect(first.created).toBe(3);
    expect(second.ids).toEqual(first.ids);
    expect(JSON.stringify(project(log, first.head))).not.toMatch(/call_a|fc_a/);

    const chat = appendTranscript(log, [
      { role: 'user', content: 'weather?' },
      { role: 'assistant', content: null, tool_calls: [{ id: 'call_c', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Oslo"}' } }] },
      { role: 'tool', tool_call_id: 'call_c', content: '14C, rain' },
    ]);
    expect(chat.ids).toEqual(first.ids);
  });

  it('does not fork on cache_control, a thinking signature, or string versus block text', () => {
    const log = makeLog();
    const plain = appendTranscript(log, [
      { role: 'user', content: 'hello' },
      { role: 'assistant', content: [{ type: 'thinking', thinking: 'greet back', signature: 'sig_aaaa' }, { type: 'text', text: 'hi' }] },
    ]);
    const decorated = appendTranscript(log, [
      { role: 'user', content: [{ type: 'text', text: 'hello', cache_control: { type: 'ephemeral' } }] },
      { role: 'assistant', content: [{ type: 'thinking', thinking: 'greet back', signature: 'sig_bbbb' }, { type: 'text', text: 'hi' }] },
    ]);
    expect(decorated.ids).toEqual(plain.ids);
  });

  it('treats absent, null and empty content as one state', () => {
    const log = makeLog();
    const a = appendTranscript(log, [{ role: 'assistant', content: null }]);
    const b = appendTranscript(log, [{ role: 'assistant', content: '' }]);
    const c = appendTranscript(log, [{ role: 'assistant' }]);
    expect(new Set([a.head, b.head, c.head]).size).toBe(1);
  });

  it('projects no provider id anywhere in the identity', () => {
    const log = makeLog();
    const { head } = appendTranscript(log, [...anthropicRun('zzz'), ...openaiRun('zzz').slice(1)]);
    const projected = JSON.stringify(project(log, head));
    expect(projected).not.toMatch(/toolu_|call_zzz|msg_zzz/);
    expect(projected).toMatch(/"back":1,"index":1/);
  });
});

describe('transcripts: things that must NOT collide', () => {
  it('forks where the tool input changed, and blame names the content', () => {
    const log = makeLog();
    const oslo = appendTranscript(log, anthropicRun('a'));
    const bergen = appendTranscript(log, anthropicRun('b', { city: 'Bergen' }));

    const fork = forkPoint(log, oslo.head, bergen.head);
    expect(fork.base).toBe(oslo.ids[0]);
    expect(fork.a).toHaveLength(3);
    expect(fork.divergedOn.map((d) => d.field)).toEqual(['content']);
  });

  it('keeps two results swapped between two parallel calls apart', () => {
    const log = makeLog();
    const straight = appendTranscript(log, [
      ...anthropicRun('a').slice(0, 2),
      { role: 'user', content: [
        { type: 'tool_result', tool_use_id: 'toolu_a_w', content: 'X' },
        { type: 'tool_result', tool_use_id: 'toolu_a_t', content: 'Y' },
      ] },
    ]);
    const crossed = appendTranscript(log, [
      ...anthropicRun('b').slice(0, 2),
      { role: 'user', content: [
        { type: 'tool_result', tool_use_id: 'toolu_b_t', content: 'X' },
        { type: 'tool_result', tool_use_id: 'toolu_b_w', content: 'Y' },
      ] },
    ]);
    expect(crossed.ids[1]).toBe(straight.ids[1]);
    expect(crossed.head).not.toBe(straight.head);
  });

  it('keeps a failed tool result apart from a successful one with the same text', () => {
    const log = makeLog();
    const prefix = anthropicRun('a').slice(0, 2);
    const ok = appendTranscript(log, [...prefix, { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_a_w', content: 'timeout' }] }]);
    const failed = appendTranscript(log, [...prefix, { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_a_w', content: 'timeout', is_error: true }] }]);
    expect(failed.head).not.toBe(ok.head);
  });

  it('keeps an unparseable arguments string apart from a parsed call', () => {
    const log = makeLog();
    const good = appendTranscript(log, openaiRun('a').slice(0, 2));
    const truncated = appendTranscript(log, openaiRun('b', '{"city":"Oslo","units"').slice(0, 2));
    expect(truncated.head).not.toBe(good.head);
  });

  it('shares the call across providers and parts at the result, where their message shapes differ', () => {
    const log = makeLog();
    const anthropic = appendTranscript(log, [
      { role: 'user', content: 'weather?' },
      { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: { city: 'Oslo' } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', content: '14C, rain' }] },
    ]);
    const openai = appendTranscript(log, [
      { role: 'user', content: 'weather?' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Oslo"}' } }] },
      { role: 'tool', tool_call_id: 'call_1', content: '14C, rain' },
    ]);
    expect(openai.ids.slice(0, 2)).toEqual(anthropic.ids.slice(0, 2));
    expect(forkPoint(log, anthropic.head, openai.head).divergedOn.map((d) => d.field)).toEqual(['role']);
  });

  it('refuses a Responses item it has no mapping for', () => {
    const log = makeLog();
    expect(codeOf(() => appendTranscript(log, [{ type: 'reasoning', id: 'rs_1', summary: [] }]))).toBe('badTranscript');
  });

  it('keeps different roles and different extra identity fields apart', () => {
    const log = makeLog(SCOPE);
    const opus = appendTranscript(log, [{ role: 'user', content: 'hi' }], { fields: { model: 'opus', at: 'a' } });
    const again = appendTranscript(log, [{ role: 'user', content: 'hi' }], { fields: { model: 'opus', at: 'b' } });
    const sonnet = appendTranscript(log, [{ role: 'user', content: 'hi' }], { fields: { model: 'sonnet', at: 'a' } });
    const system = appendTranscript(log, [{ role: 'system', content: 'hi' }], { fields: { model: 'opus', at: 'a' } });
    expect(again.head).toBe(opus.head);
    expect(new Set([opus.head, sonnet.head, system.head]).size).toBe(3);
  });
});

describe('transcripts: appended a turn at a time, the way an agent loop has them', () => {
  it('reaches the same ids as the whole transcript appended at once', () => {
    const whole = makeLog();
    const expected = appendTranscript(whole, anthropicRun('a'));

    const log = makeLog();
    let head: string | undefined;
    const ids: string[] = [];
    for (const message of anthropicRun('b')) {
      const result = appendTranscript(log, [message], head === undefined ? {} : { parent: head });
      head = result.head;
      ids.push(...result.ids);
    }
    expect(ids).toEqual(expected.ids);
  });

  it('resolves a result against a node that other runs reached under other ids', () => {
    const log = makeLog();
    const first = appendTranscript(log, openaiRun('a').slice(0, 2));
    const second = appendTranscript(log, openaiRun('b').slice(0, 2));
    expect(second.head).toBe(first.head);

    const a = appendTranscript(log, [openaiRun('a')[2]], { parent: first.head });
    const b = appendTranscript(log, [openaiRun('b')[2]], { parent: second.head });
    expect(b.head).toBe(a.head);
    expect(b.created).toBe(0);
  });

  it('records the provider ids and the response envelope without hashing them', () => {
    const log = makeLog();
    const { ids } = appendTranscript(log, anthropicRun('a'));
    appendTranscript(log, anthropicRun('b'));

    const node = log.node(ids[1] as string);
    expect(node.observations).toHaveLength(2);
    expect(node.observations.map((o) => o.fields.callIds)).toEqual([
      ['toolu_a_w', 'toolu_a_t'],
      ['toolu_b_w', 'toolu_b_t'],
    ]);
    expect(node.observations[0]?.fields.envelope).toMatchObject({ id: 'msg_a', stop_reason: 'tool_use' });
    expect(Object.keys(node.identity).sort()).toEqual(['content', 'role']);
  });

  it('returns the parent as the head when there is nothing to append', () => {
    const log = makeLog();
    const { head } = appendTranscript(log, [{ role: 'user', content: 'hi' }]);
    expect(appendTranscript(log, [], { parent: head })).toEqual({ ids: [], head, created: 0 });
  });

  it('survives a snapshot round trip', () => {
    const log = makeLog();
    const { head } = appendTranscript(log, anthropicRun('a'));
    const reloaded = TrajectoryLog.from(JSON.parse(JSON.stringify(log.toJSON())));
    expect(project(reloaded, head)).toEqual(project(log, head));
    expect(appendTranscript(reloaded, anthropicRun('c')).created).toBe(0);
  });
});

describe('transcripts: refused rather than guessed at', () => {
  it('refuses a result whose call was never issued', () => {
    const log = makeLog();
    const orphan = [{ role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_missing', content: 'x' }] }];
    expect(codeOf(() => appendTranscript(log, orphan))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, [{ role: 'tool', tool_call_id: 'call_missing', content: 'x' }]))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, [{ type: 'function_call_output', call_id: 'call_missing', output: 'x' }]))).toBe('badTranscript');
  });

  it('leaves the log untouched when a later message is refused', () => {
    const log = makeLog();
    const messages = [...anthropicRun('a'), { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_nope', content: 'x' }] }];
    expect(codeOf(() => appendTranscript(log, messages))).toBe('badTranscript');
    expect(log.size).toBe(0);
    expect(log.appends).toBe(0);

    const unencodable = [{ role: 'user', content: 'hi' }, { role: 'user', content: [{ type: 'text', text: 'n', score: Number.NaN }] }];
    expect(codeOf(() => appendTranscript(log, unencodable))).toBe('unencodable');
    expect(log.size).toBe(0);
  });

  it('refuses malformed messages, blocks and tool calls', () => {
    const log = makeLog();
    expect(codeOf(() => appendTranscript(log, [{ content: 'no role' }]))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, ['just a string']))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, [{ role: 'user', content: 42 }]))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, [{ role: 'user', content: [{ text: 'untyped' }] }]))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, [{ role: 'assistant', content: [{ type: 'tool_use', name: 'f', input: {} }] }]))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, [{ role: 'assistant', tool_calls: [{ type: 'function', function: { name: 'f' } }] }]))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, { role: 'user' } as unknown as unknown[]))).toBe('badTranscript');
  });

  it('refuses no messages with no parent, an unknown parent, and a reserved extra field', () => {
    const log = makeLog();
    expect(codeOf(() => appendTranscript(log, []))).toBe('badTranscript');
    expect(codeOf(() => appendTranscript(log, [{ role: 'user', content: 'hi' }], { parent: 'f'.repeat(64) }))).toBe('unknownNode');
    expect(codeOf(() => appendTranscript(log, [{ role: 'user', content: 'hi' }], { fields: { role: 'x' } }))).toBe('badTranscript');
  });

  it('still refuses an extra field the scope does not classify', () => {
    const log = makeLog();
    expect(codeOf(() => appendTranscript(log, [{ role: 'user', content: 'hi' }], { fields: { model: 'opus' } }))).toBe('unclassifiedField');
    expect(log.size).toBe(0);
  });
});
