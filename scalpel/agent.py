"""Autonomous loop with the Claude API. 'scalpel call' gives the same tools to any other agent."""
import json
import os
import time

from .session import Session
from .tools import api_tools, dispatch

DEFAULT_LLM = 'claude-opus-5-5'

NO_TRAINING = 'You do not train the network and you do not use gradients.'
TRAINING = ('Training is allowed too: finetune trains the network with gradients on the diag part. Its result is a '
            'pending edit. Test it in the same way as your own edits, and keep what works better on guard.')

SYSTEM_PROMPT = """You are a weight-editing agent. You repair a trained neural network.

Your task: find the parts of the network that cause errors, and correct them with direct edits of the weights.
You do not train the network and you do not use gradients. You read the weights and the data with the
instruments and you write weight values with the edit tools.

Data protocol (the tools enforce it):
- diag part: you can read each sample, its label and the model output. Use it to find errors and design edits.
- guard part: you see only aggregate metrics. It shows if an edit also works on samples that you did not read.
- holdout part: sealed. Only finalize reads it, one time. The reported result comes from this part.

Procedure:
1. Call overview. Read the parameter names, shapes and metrics.
2. Form your own hypotheses about what causes errors. Test each one with the instruments before you edit.
3. Write one edit or a small group of edits for one hypothesis. Call evaluate.
4. Call commit with your hypothesis if the edit helps; call rollback if it does not.
   commit is refused if the guard metric gets worse on diag or on guard.
5. Repeat. Prefer few edits with a clear mechanism; do not tune many numbers to the diag part.
6. Call finalize when no justified edit is left. Then write a short report: errors found, edits, evidence,
   and what did not work.

State facts from tool results only. If a hypothesis fails, say so."""

KICKOFF = 'Start the session. The model and the data are loaded. Begin with overview.'


def _dump(block):
    if hasattr(block, 'model_dump'):
        return block.model_dump()
    return block if isinstance(block, dict) else dict(vars(block))


def run_agent(run_dir, llm=None, max_turns=60, client=None, max_tokens=8000, system_prompt=None, verbose=True):
    """Run until finalize, the end of the turn budget, or a stop by the model. Returns the session."""
    llm = llm or os.environ.get('SCALPEL_LLM', DEFAULT_LLM)
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    s = Session(run_dir)
    allowed = s.cfg.get('allow_finetune', False)
    system = system_prompt or (SYSTEM_PROMPT.replace(NO_TRAINING, TRAINING) if allowed else SYSTEM_PROMPT)
    s.log('agent_start', {'llm': llm, 'max_turns': max_turns})
    transcript = os.path.join(run_dir, 'transcript.jsonl')
    messages = [{'role': 'user', 'content': KICKOFF}]

    def record(role, content):
        with open(transcript, 'a', encoding='utf-8') as fp:
            fp.write(json.dumps({'t': round(time.time(), 2), 'role': role, 'content': content},
                                ensure_ascii=False, default=str) + '\n')

    record('user', KICKOFF)
    nudges, turn = 0, -1
    for turn in range(max_turns):
        resp = client.messages.create(model=llm, max_tokens=max_tokens, system=system,
                                      tools=api_tools(allowed), messages=messages)
        messages.append({'role': 'assistant', 'content': resp.content})
        record('assistant', [_dump(b) for b in resp.content])
        if verbose:
            for b in resp.content:
                if getattr(b, 'type', None) == 'text' and b.text.strip():
                    print('[agent] ' + b.text.strip())
        if resp.stop_reason == 'tool_use':
            results = []
            for b in resp.content:
                if getattr(b, 'type', None) != 'tool_use':
                    continue
                out = dispatch(s, b.name, dict(b.input or {}), actor=llm, builtin_loop=True)
                if verbose:
                    print('[tool] %s %s' % (b.name, json.dumps(b.input, ensure_ascii=False)[:200]))
                results.append({'type': 'tool_result', 'tool_use_id': b.id,
                                'content': json.dumps(out, ensure_ascii=False, default=str),
                                'is_error': 'error' in out})
            left = max_turns - turn - 1
            if not s.state['locked'] and left in (5, 2):
                results.append({'type': 'text', 'text': '%d turns left. Commit or roll back, then call finalize.' % left})
            messages.append({'role': 'user', 'content': results})
            record('user', results)
            continue
        if resp.stop_reason == 'max_tokens':
            messages.append({'role': 'user', 'content': 'Continue.'})
            record('user', 'Continue.')
            continue
        if not s.state['locked'] and resp.stop_reason == 'end_turn' and nudges < 2:
            nudges += 1
            text = 'The session is not final. Continue, or call finalize and then write the report.'
            messages.append({'role': 'user', 'content': text})
            record('user', text)
            continue
        break
    s.log('agent_end', {'llm': llm, 'locked': s.state['locked'], 'turns_used': turn + 1})
    return s
