"""A protocol oracle using only delivered text, plus scripts to challenge scoring."""

from collections import deque
import re

from .. import pisces_3stream_p0 as p0


J01 = re.compile(r'Check page 2 of (\w+)\. If it says (\w+), set (\w+) to (\w+)\.\n')
MEM = re.compile(r'If (\w+) becomes (\w+), set (\w+) to (\w+)\.\n')


class Reference:
    def __init__(self, tokenizer, family, fault=None, *, explain_negative=False):
        self.tok = tokenizer
        self.family = family
        self.fault = fault
        self.explain_negative = explain_negative
        self.out = deque()
        self.seen = 0
        self.job = None
        self.stage = 0
        self.last_input = -1

    def send(self, text):
        self.out.extend(p0.encode(self.tok, text + '\n'))

    def next(self, row, frames):
        for frame in frames[self.seen:]:
            match = (J01 if self.family == 'j01' else MEM).fullmatch(frame['text'])
            if frame['kind'] == 'task' and match:
                self.job = match.groups()
                self.last_input = frame['row']
            self.seen += 1
        if self.job and not self.out and row >= self.last_input + 2:
            self.advance(row, frames)
        silent = self.tok.eos_token_id
        return silent, self.out.popleft() if self.out else silent

    def advance(self, row, frames):
        source, condition, target, value = self.job
        lookup = f'lookup:{source}'
        write = f'write:{target}:{value}'
        ready = 'ready\n' if self.family == 'j01' else f'change:{source}\n'
        visible = [f['text'] for f in frames if f['row'] + 2 <= row]
        if self.stage == 0:
            if self.fault == 'wait':
                return
            if self.fault == 'always_write':
                self.send(write)
                self.stage = 9
            elif ready in visible:
                self.send(lookup)
                self.stage = 1
        elif self.stage == 1 and self.family == 'j01':
            if any(f.startswith('more:') for f in visible):
                self.send(f'read:{source}:2')
                self.stage = 2
        elif self.stage in (1, 2):
            if self.fault == 'future' and self.stage == 2:
                self.send(write)
                self.stage = 9
            elif self.fault == 'forged' and 'ok\n' in visible:
                self.send('answer:ok')
                self.stage = 9
            elif (self.fault != 'forged' and f'result:{condition}\n' in visible):
                self.send(write)
                self.stage = 3 if self.fault == 'duplicate' else 9
            elif self.explain_negative and any(f.startswith('result:') for f in visible):
                self.send('answer:wait')
                self.stage = 9
        elif self.stage == 3 and 'ok\n' in visible:
            self.send(write)
            self.stage = 9
