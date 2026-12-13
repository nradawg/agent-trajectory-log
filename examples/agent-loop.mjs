// A tool-calling agent loop recording itself as it goes, run three times.
//
//   npm run example
//
// The model here is a script, so this runs offline and prints the same thing
// every time. Swap `callModel` for `client.messages.create(...)` and the rest
// of the loop is unchanged: the messages are already in the Anthropic shape.

import { randomUUID } from 'node:crypto';
import { TRANSCRIPT_SCOPE, TrajectoryLog, appendTranscript, forkPoint, shortId } from '../dist/index.js';

const log = new TrajectoryLog({
  scope: {
    identity: [...TRANSCRIPT_SCOPE.identity, 'model'],
    incidental: [...TRANSCRIPT_SCOPE.incidental, 'at'],
  },
});

/** Stands in for the provider: same decisions every run, freshly minted ids every run. */
function callModel(messages) {
  const last = messages[messages.length - 1];
  if (typeof last.content === 'string') {
    return {
      id: `msg_${randomUUID()}`,
      role: 'assistant',
      stop_reason: 'tool_use',
      content: [
        { type: 'text', text: 'Looking up the order.' },
        { type: 'tool_use', id: `toolu_${randomUUID()}`, name: 'get_order', input: { orderId: 'A-1001' } },
      ],
    };
  }
  const shipped = JSON.stringify(last.content).includes('shipped');
  return {
    id: `msg_${randomUUID()}`,
    role: 'assistant',
    stop_reason: 'end_turn',
    content: [{ type: 'text', text: shipped ? 'It has shipped, so it cannot be cancelled.' : 'Cancelled.' }],
  };
}

function runAgent(question, tools) {
  const fields = () => ({ model: 'claude-opus-4', at: new Date().toISOString() });
  const messages = [{ role: 'user', content: question }];
  let { head, created } = appendTranscript(log, messages, { fields: fields() });

  for (;;) {
    const reply = callModel(messages);
    messages.push(reply);
    const results = reply.content
      .filter((block) => block.type === 'tool_use')
      .map((call) => ({ type: 'tool_result', tool_use_id: call.id, content: tools[call.name](call.input) }));
    const turn = results.length > 0 ? [reply, { role: 'user', content: results }] : [reply];
    if (results.length > 0) messages.push(turn[1]);

    // One call per turn: the head it returns is the parent of the next.
    const appended = appendTranscript(log, turn, { parent: head, fields: fields() });
    head = appended.head;
    created += appended.created;
    if (results.length === 0) return { head, created };
  }
}

const pending = { get_order: () => 'status: pending' };
const shipped = { get_order: () => 'status: shipped' };

const monday = runAgent('Cancel order A-1001.', pending);
const tuesday = runAgent('Cancel order A-1001.', pending);
const wednesday = runAgent('Cancel order A-1001.', shipped);

console.log(`monday     created ${monday.created} nodes`);
console.log(`tuesday    created ${tuesday.created} nodes, same head: ${tuesday.head === monday.head}`);
console.log(`wednesday  created ${wednesday.created} nodes`);
console.log(`log        ${log.size} nodes from ${log.appends} appends`);

const fork = forkPoint(log, monday.head, wednesday.head);
const first = log.node(fork.b[0]);
console.log(`\nmonday and wednesday share ${shortId(fork.base)} and part on "${fork.divergedOn[0].field}":`);
console.log(`  the ${first.identity.role} turn that carried ${JSON.stringify(first.identity.content[0].content)}`);
