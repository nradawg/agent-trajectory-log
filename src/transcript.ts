/**
 * Provider transcripts in, trajectory nodes out.
 *
 * Nobody has steps shaped like this library's steps. What people have is the
 * `messages` array they send to a model: Anthropic Messages content blocks
 * (`tool_use`, `tool_result`) or OpenAI Chat Completions messages
 * (`tool_calls`, `role: "tool"`). Appending those verbatim is the too-inclusive
 * mistake with nobody having chosen it, because every tool call carries an id
 * the provider minted for that one response (`toolu_…`, `call_…`). Hash it and
 * two runs that did exactly the same thing never share a node past the first
 * tool call.
 *
 * Deleting the id is the other mistake. It is the only thing saying which
 * result answers which call, and two results swapped between two parallel
 * calls is a different state. So the id is replaced, not removed: a result
 * names its call by position — how many messages back the call was issued and
 * which call of that message it was — and the provider's id is recorded on the
 * node as incidental data. Position survives a re-run. The minted id does not.
 */

import { type Json, type Scope, TrajectoryError, normalize, shortId } from './canonical.js';
import type { TrajectoryLog } from './log.js';

/**
 * The scope a log needs for {@link appendTranscript}. Spread it and add your
 * own fields — the model id and the tool schema version belong in `identity`,
 * wall-clock times in `incidental` — then pass their values as `fields`.
 */
export const TRANSCRIPT_SCOPE: Scope = Object.freeze({
  identity: Object.freeze(['role', 'content']),
  incidental: Object.freeze(['callIds', 'envelope']),
});

const RESERVED = new Set(['role', 'content', 'callIds', 'envelope']);

/** Where a tool result's call was issued: `back` messages ago, as that message's `index`-th call. */
export interface CallReference {
  readonly back: number;
  readonly index: number;
}

export interface TranscriptOptions {
  /** The node these messages continue from. Omitted starts a new root. */
  readonly parent?: string;
  /**
   * Extra fields recorded on every message, for whatever else the scope
   * classifies: `{ model, toolSchemaVersion }`. They are not defaulted, for the
   * reason nothing else in the scope is.
   */
  readonly fields?: Readonly<Record<string, unknown>>;
}

export interface TranscriptResult {
  /** One id per message, in order. */
  readonly ids: readonly string[];
  /** The last message's node, or `parent` when no messages were given. Pass it as the next `parent`. */
  readonly head: string;
  /** How many messages made a new node. Zero means this run retraced a known one. */
  readonly created: number;
}

/**
 * Append a run of provider messages as a chain, one node per message.
 *
 * Accepts Anthropic Messages (`content` as a string or as blocks), OpenAI
 * Chat Completions (`tool_calls`, `role: "tool"` with `tool_call_id`) and
 * OpenAI Responses items (`function_call`, `function_call_output`), and maps
 * them onto one block form: `text`, `tool_call` with a parsed `input`, and
 * `tool_result` with a positional `call`. Every message is converted and
 * checked before the first is appended, so a transcript that is refused leaves
 * the log as it was.
 */
export function appendTranscript(
  log: TrajectoryLog,
  messages: readonly unknown[],
  options: TranscriptOptions = {},
): TranscriptResult {
  if (!Array.isArray(messages)) {
    throw bad(`appendTranscript was given ${describe(messages)} where the messages array belongs.`);
  }
  const parent = options.parent;
  if (parent !== undefined) log.node(parent);
  if (messages.length === 0) {
    if (parent === undefined) {
      throw bad(
        `appendTranscript was given no messages and no parent, so there is no node to return as the head. Returning nothing would let the next call start a second root without anyone having asked for one.`,
      );
    }
    return { ids: [], head: parent, created: 0 };
  }

  const extra = options.fields ?? {};
  for (const key of Object.keys(extra)) {
    if (RESERVED.has(key)) {
      throw bad(
        `options.fields names "${key}", which appendTranscript derives from each message. Letting a caller's value replace it would file every message under the same content. Rename the field.`,
      );
    }
  }

  const declared: string[][] = [];
  const steps: Record<string, unknown>[] = [];
  for (let i = 0; i < messages.length; i++) {
    const resolve = (id: string): CallReference => resolveCall(log, parent, declared, i, id);
    const step = convertMessage(messages[i], i, resolve);
    declared.push(step.callIds);
    const fields = { ...extra, ...step };
    // Checked here rather than left to append(), so that a value the encoding
    // refuses in message nine does not leave messages one to eight behind.
    normalize(fields, `messages[${i}]`);
    steps.push(fields);
  }

  const ids: string[] = [];
  let head = parent;
  let created = 0;
  for (const fields of steps) {
    const result = log.append({ parents: head === undefined ? [] : [head], fields });
    if (result.created) created++;
    ids.push(result.id);
    head = result.id;
  }
  return { ids, head: head as string, created };
}

interface ConvertedMessage {
  role: string;
  content: Json[];
  callIds: string[];
  envelope: Record<string, unknown>;
}

function convertMessage(
  message: unknown,
  index: number,
  resolve: (id: string) => CallReference,
): ConvertedMessage {
  const at = `messages[${index}]`;

  // OpenAI Responses API: calls and their outputs are items of their own, with
  // a type where a role would be and a call_id the provider minted.
  if (isRecord(message) && message.role === undefined && typeof message.call_id === 'string') {
    const { type, call_id: callId, name, arguments: args, output, ...envelope } = message;
    if (type === 'function_call' && typeof name === 'string') {
      const content = [normalize({ type: 'tool_call', name, input: parseArguments(args) }, at)];
      return { role: 'assistant', content, callIds: [callId], envelope: defined(envelope) };
    }
    if (type === 'function_call_output') {
      const call = resolve(callId);
      const inner = convertContent(output, `${at}.output`, [], resolve);
      const content = [normalize({ type: 'tool_result', call, content: inner, isError: false }, at)];
      return { role: 'tool', content, callIds: [], envelope: defined(envelope) };
    }
  }

  if (!isRecord(message) || typeof message.role !== 'string') {
    throw bad(
      `${at} is ${describe(message)}, not a message with a string "role". A transcript entry without a role cannot be told apart from the turn before it.`,
    );
  }

  const callIds: string[] = [];
  let content = convertContent(message.content, `${at}.content`, callIds, resolve);

  // OpenAI Chat Completions: calls sit beside the content, not inside it.
  if (message.tool_calls !== undefined && message.tool_calls !== null) {
    if (!Array.isArray(message.tool_calls)) {
      throw bad(`${at}.tool_calls is ${describe(message.tool_calls)}, not an array of tool calls.`);
    }
    message.tool_calls.forEach((call: unknown, c: number) => {
      const fn = isRecord(call) && isRecord(call.function) ? call.function : undefined;
      if (!isRecord(call) || typeof call.id !== 'string' || !fn || typeof fn.name !== 'string') {
        throw bad(
          `${at}.tool_calls[${c}] is not a function tool call with a string "id" and a "function.name". Without the id no later result can be matched to it.`,
        );
      }
      callIds.push(call.id);
      content.push(
        normalize({ type: 'tool_call', name: fn.name, input: parseArguments(fn.arguments) }, `${at}.tool_calls[${c}]`),
      );
    });
  }

  // OpenAI Chat Completions: one result per message, named by tool_call_id.
  if (message.tool_call_id !== undefined) {
    if (typeof message.tool_call_id !== 'string') {
      throw bad(`${at}.tool_call_id is ${describe(message.tool_call_id)}, not a string.`);
    }
    const call = resolve(message.tool_call_id);
    content = [normalize({ type: 'tool_result', call, content, isError: false }, at)];
  }

  // Everything else on the message — the response id, usage, the stop reason —
  // is recorded and never hashed. If one of them decides what the agent does
  // next, it has to be passed as a field and classified like any other.
  const { role, content: _content, tool_calls: _calls, tool_call_id: _ref, ...envelope } = message;
  return { role, content, callIds, envelope: defined(envelope) };
}

/** An envelope key set to undefined was never sent, and the encoding refuses undefined rather than guess. */
function defined(record: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(record)) if (value !== undefined) out[key] = value;
  return out;
}

function convertContent(
  content: unknown,
  at: string,
  callIds: string[],
  resolve: (id: string) => CallReference,
): Json[] {
  // An absent, null and empty content are one state: the turn said nothing.
  if (content === undefined || content === null || content === '') return [];
  if (typeof content === 'string') return [{ type: 'text', text: content }];
  if (!Array.isArray(content)) {
    throw bad(`${at} is ${describe(content)}, where a string or an array of content blocks belongs.`);
  }

  return content.map((block: unknown, b: number): Json => {
    const here = `${at}[${b}]`;
    if (!isRecord(block) || typeof block.type !== 'string') {
      throw bad(`${here} is ${describe(block)}, not a content block with a string "type".`);
    }
    // cache_control is a billing instruction to the provider, a thinking
    // signature and redacted thinking data are opaque bytes minted per
    // response. None of them is something the agent did.
    const { cache_control: _cache, ...rest } = block;
    const type = block.type;

    if (type === 'thinking') {
      const { signature: _signature, ...kept } = rest;
      return normalize(kept, here);
    }
    if (type === 'redacted_thinking') {
      const { data: _data, ...kept } = rest;
      return normalize(kept, here);
    }

    // tool_use, server_tool_use, mcp_tool_use: the call, minus its minted id.
    if (type.endsWith('tool_use')) {
      if (typeof block.id !== 'string') {
        throw bad(`${here} is a ${type} block without a string "id". Without the id no later result can be matched to it.`);
      }
      callIds.push(block.id);
      const { id: _id, type: _type, ...kept } = rest;
      return normalize({ ...kept, type: type === 'tool_use' ? 'tool_call' : type }, here);
    }

    // tool_result and its server-side relatives: the result, naming its call by position.
    if (typeof block.tool_use_id === 'string') {
      const call = resolve(block.tool_use_id);
      const { tool_use_id: _ref, ...kept } = rest;
      if (type === 'tool_result') {
        const { content: inner, is_error: isError, type: _type, ...others } = kept;
        return normalize(
          {
            ...others,
            type: 'tool_result',
            call,
            content: convertContent(inner, `${here}.content`, callIds, resolve),
            isError: isError === true,
          },
          here,
        );
      }
      return normalize({ ...kept, call }, here);
    }

    return normalize(rest, here);
  });
}

/**
 * OpenAI sends arguments as a JSON string, so `{"a":1,"b":2}` and
 * `{"b":2,"a":1}` are different bytes for one call. Parsing lets the canonical
 * encoding sort the keys. A string that does not parse is kept as it is: the
 * model really did emit that, and it is a different step from a valid call.
 */
function parseArguments(raw: unknown): unknown {
  if (typeof raw !== 'string') return raw === undefined ? null : raw;
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    return raw;
  }
}

function resolveCall(
  log: TrajectoryLog,
  parent: string | undefined,
  declared: readonly string[][],
  index: number,
  id: string,
): CallReference {
  for (let back = 1; back <= index; back++) {
    const at = declared[index - back]?.indexOf(id) ?? -1;
    if (at >= 0) return { back, index: at };
  }

  // Not issued in this batch, so it was issued before it. The ids recorded on
  // the ancestors are the only place that is written down, which is what
  // recording incidental fields instead of discarding them is for. A node
  // reached by several runs holds each run's ids, and ids are unique to a run.
  let cursor = parent;
  let back = index + 1;
  while (cursor !== undefined) {
    const node = log.node(cursor);
    for (const observation of node.observations) {
      const ids = observation.fields.callIds;
      if (Array.isArray(ids)) {
        const at = ids.indexOf(id);
        if (at >= 0) return { back, index: at };
      }
    }
    cursor = node.parents[0];
    back++;
  }

  throw bad(
    `messages[${index}] carries a tool result for call ${JSON.stringify(id)}, but no earlier message in this transcript or in the history behind ${parent === undefined ? 'it' : shortId(parent)} issued that call. A result is recorded by the position of its call, because the provider's id changes on every run, so a result whose call cannot be found has no stable name: hashing the raw id would fork this branch from every other run, and dropping it would merge results that answer different calls. Append the message that issued the call first, or pass its node as options.parent.`,
  );
}

function bad(message: string): TrajectoryError {
  return new TrajectoryError(message, 'badTranscript');
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function describe(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  return typeof value === 'object' ? 'an object' : `a ${typeof value}`;
}
