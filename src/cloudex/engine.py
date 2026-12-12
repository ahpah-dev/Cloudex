"""Greedy, sampled and prompt-lookup decoding for one local session."""

import math
from dataclasses import dataclass
from threading import RLock
from time import perf_counter

import torch

from .cache import SessionCache
from .models import check_config, load_local


@dataclass(frozen=True)
class Result:
    tokens: list[int]
    prompt_tokens: int
    reused_tokens: int
    accepted_drafts: int
    first_token_ms: float
    seconds: float
    cache_bytes: int


class Lookup:
    """Index the most recent continuation of each three-token phrase."""

    def __init__(self):
        self.last = {}
        self.indexed = 0

    def propose(self, history, limit):
        end = len(history)
        if limit <= 0 or end < 4:
            return []
        for i in range(max(3, self.indexed), end):
            self.last[tuple(history[i - 3 : i])] = i
        self.indexed = end
        start = self.last.get(tuple(history[-3:]))
        return [] if start is None else history[start : start + limit]


def sample(logits, temperature, top_k):
    if temperature == 0:
        return logits.argmax(-1)
    values, ids = logits.float().topk(min(top_k, logits.size(-1)), dim=-1)
    probs = ((values - values.amax(-1, keepdim=True)) / temperature).softmax(-1)
    return ids.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)


class Engine:
    """One single-user prefix cache. Calls are serialized per instance."""

    def __init__(self, model, tokenizer, *, kv="native", chunk_size=512):
        check_config(model.config)
        if kv not in ("native", "int8") or chunk_size < 1:
            raise ValueError("Use native or int8 for kv and a positive chunk_size")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.compact = kv == "int8"
        self.chunk_size = chunk_size
        self.device = model.get_input_embeddings().weight.device
        self.context = model.config.max_position_embeddings
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self._lock = RLock()
        self.reset()

    @classmethod
    def open(cls, path, *, kv="native", chunk_size=512, **options):
        return cls(*load_local(path, **options), kv=kv, chunk_size=chunk_size)

    def reset(self):
        with self._lock:
            self.cache = SessionCache(self.model.config.num_hidden_layers, self.compact)

    def encode(self, prompt, *, chat=False):
        if chat:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
            )
        return self.tokenizer.encode(prompt, add_special_tokens=True)

    def generate(self, prompt, *, chat=False, **options):
        result = self.generate_ids(self.encode(prompt, chat=chat), **options)
        return self.tokenizer.decode(result.tokens, skip_special_tokens=True)

    def _forward(self, tokens, keep=1):
        ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
        out = self.model(
            input_ids=ids,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=keep,
            return_dict=True,
        )
        return out.logits[0]

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt,
        *,
        max_new_tokens=64,
        temperature=0.0,
        top_k=40,
        draft_tokens=0,
        ignore_eos=False,
        on_token=None,
    ) -> Result:
        prompt = list(prompt)
        if not prompt or max_new_tokens < 1:
            raise ValueError("Provide a nonempty prompt and positive token budget")
        if len(prompt) + max_new_tokens > self.context:
            raise ValueError(f"Prompt and output exceed the {self.context}-token context")
        if temperature < 0 or not math.isfinite(temperature) or top_k < 1:
            raise ValueError("Invalid temperature or top_k")
        if draft_tokens < 0 or (draft_tokens and temperature):
            raise ValueError("Prompt lookup requires greedy decoding and a nonnegative draft size")

        if not all(isinstance(t, int) and 0 <= t < self.model.config.vocab_size for t in prompt):
            raise ValueError("Prompt contains a token outside the model vocabulary")

        with self._lock:
            try:
                return self._decode(
                    prompt, max_new_tokens, temperature, top_k, draft_tokens, ignore_eos, on_token
                )
            except BaseException:
                # A failed forward can leave different layers at different positions.
                self.reset()
                raise

    def _decode(self, prompt, budget, temperature, top_k, draft_tokens, ignore_eos, on_token):
        t0 = perf_counter()
        end = len(prompt) + budget
        reuse = self.cache.prepare(prompt, end - 1)
        for start in range(reuse, len(prompt), self.chunk_size):
            logits = self._forward(prompt[start : start + self.chunk_size])
        token = sample(logits[-1:], temperature, top_k).item()
        first = perf_counter()
        history = prompt + [token]
        if on_token is not None:
            on_token(token)
        accepted = 0
        lookup = Lookup()
        stop = set() if ignore_eos else self.eos

        # At each boundary the final token is pending. All earlier states are in KV.
        while len(history) < end and history[-1] not in stop:
            proposal = lookup.propose(history, min(draft_tokens, end - len(history) - 1))
            block = [history[-1], *proposal]
            logits = self._forward(block, keep=len(block))
            guesses = sample(logits, temperature, top_k).tolist()
            for i, predicted in enumerate(guesses):
                history.append(predicted)
                if on_token is not None:
                    on_token(predicted)
                if predicted in stop or i == len(proposal) or predicted != proposal[i]:
                    break
                accepted += 1
            if proposal:
                self.cache.crop(len(history) - 1)
        self.cache.tokens = history[:-1]
        return Result(
            history[len(prompt) :],
            len(prompt),
            reuse,
            accepted,
            (first - t0) * 1000,
            perf_counter() - t0,
            self.cache.nbytes,
        )
