"""Original, bounded byte-level BPE for explicit GGUF qwen2/qwen35 variants.

This is a narrow text codec, not a model runner. Unsupported tokenizer
variants fail closed until their behavior is verified independently.
"""

from heapq import heappop, heappush
from unicodedata import category, normalize

from .gguf_index import TokenizerInventory


MAX_TEXT_BYTES = 1024 * 1024
MAX_PIECE_BYTES = 8192


def _byte_alphabet() -> tuple[str, ...]:
    # The printable Latin-1 subset remains readable; every other byte gets
    # a distinct code point outside that subset. This is a bijection.
    visible = (list(range(33, 127)) + list(range(161, 173)) +
               list(range(174, 256)))
    alphabet = [""] * 256
    for value in visible:
        alphabet[value] = chr(value)
    extra = 256
    for value in range(256):
        if not alphabet[value]:
            alphabet[value] = chr(extra)
            extra += 1
    return tuple(alphabet)


_BYTE_ALPHABET = _byte_alphabet()
_REVERSE_BYTES = {symbol: value for value, symbol in enumerate(_BYTE_ALPHABET)}
_CONTRACTIONS = ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d")


def _letter(char: str) -> bool:
    return category(char).startswith("L")


def _number(char: str) -> bool:
    return category(char).startswith("N")


def _mark(char: str) -> bool:
    return category(char).startswith("M")


def _qwen2_pieces(text: str, *, include_marks: bool = False):
    """Split by qwen2 rules, optionally grouping Unicode marks for qwen35.

    This scanner is iterative and does not invoke a recursive regex engine.
    It preserves every character, including line endings and combining marks.
    """
    position = 0
    end = len(text)
    def word(char: str) -> bool:
        return _letter(char) or (include_marks and _mark(char))

    def other(char: str) -> bool:
        return not char.isspace() and not word(char) and not _number(char)

    while position < end:
        for contraction in _CONTRACTIONS:
            if text[position:position + len(contraction)].lower() == contraction:
                yield text[position:position + len(contraction)]
                position += len(contraction)
                break
        else:
            start = position
            first = text[position]
            # One optional non-letter prefix, excluding CR/LF and numbers.
            prefix = (first not in "\r\n" and not word(first) and
                      not _number(first) and position + 1 < end and
                      word(text[position + 1]))
            if word(first) or prefix:
                position += int(prefix)
                while position < end and word(text[position]):
                    position += 1
                yield text[start:position]
                continue
            if _number(first):
                position += 1
                yield text[start:position]
                continue
            # A single ASCII space may join the following punctuation run.
            punct_start = position + int(first == " ")
            if punct_start < end and other(text[punct_start]):
                position = punct_start
                while position < end and other(text[position]):
                    position += 1
                while position < end and text[position] in "\r\n":
                    position += 1
                yield text[start:position]
                continue
            if not first.isspace():
                raise ValueError("unsupported character category in text")
            while position < end and text[position].isspace():
                position += 1
            run = text[start:position]
            last_break = max(run.rfind("\r"), run.rfind("\n"))
            if last_break >= 0:
                position = start + last_break + 1
            elif position < end and len(run) > 1:
                position -= 1
            yield text[start:position]


class ByteBPETokenizer:
    """Per-model immutable vocabulary with request-local merge state."""

    def __init__(self, inventory: TokenizerInventory):
        if inventory.model != "gpt2" or inventory.pre not in ("qwen2", "qwen35"):
            raise NotImplementedError("only explicit gpt2/qwen2 or gpt2/qwen35 metadata is supported")
        if inventory.added_tokens:
            raise NotImplementedError("added GGUF tokens are not supported")
        if (inventory.token_types is not None and
                len(inventory.token_types) != len(inventory.tokens)):
            raise ValueError("token types do not match vocabulary")
        if any(index < 0 or index >= len(inventory.tokens)
               for _, index in inventory.special_ids):
            raise ValueError("special ID outside vocabulary")
        vocab = {token: index for index, token in enumerate(inventory.tokens)}
        if len(vocab) != len(inventory.tokens):
            raise ValueError("duplicate tokenizer vocabulary entry")
        if any(symbol not in vocab for symbol in _BYTE_ALPHABET):
            raise ValueError("tokenizer lacks byte fallback symbols")
        ranks: dict[tuple[str, str], int] = {}
        for rank, rule in enumerate(inventory.merges):
            parts = rule.split(" ")
            if len(parts) != 2 or not all(parts) or tuple(parts) in ranks:
                raise ValueError("invalid or duplicate BPE merge")
            if parts[0] + parts[1] not in vocab:
                raise ValueError("BPE merge result missing from vocabulary")
            ranks[(parts[0], parts[1])] = rank
        control = ({index for index, kind in enumerate(inventory.token_types)
                    if kind == 3} if inventory.token_types is not None else set())
        control.update(index for _, index in inventory.special_ids)
        special_ids = dict(inventory.special_ids)
        if (inventory.add_bos and "bos_token_id" not in special_ids or
                inventory.add_eos and "eos_token_id" not in special_ids):
            raise ValueError("automatic special token ID is missing")
        self._tokens = inventory.tokens
        self._pre = inventory.pre
        self._vocab = vocab
        self._ranks = ranks
        self._control = frozenset(control)
        self._special = {inventory.tokens[index]: index for index in control}
        self._automatic_bos = special_ids.get("bos_token_id") if inventory.add_bos else None
        self._automatic_eos = special_ids.get("eos_token_id") if inventory.add_eos else None

    def _merge_piece(self, piece: str) -> list[int]:
        encoded = piece.encode("utf-8")
        if len(encoded) > MAX_PIECE_BYTES:
            raise ValueError("pre-tokenized piece exceeds supported bound")
        symbols = [_BYTE_ALPHABET[value] for value in encoded]
        if not symbols:
            return []
        previous = [index - 1 for index in range(len(symbols))]
        following = [index + 1 for index in range(len(symbols))]
        following[-1] = -1
        generation = [0] * len(symbols)
        alive = [True] * len(symbols)
        queue = []

        def candidate(left: int) -> None:
            if left < 0 or following[left] < 0:
                return
            right = following[left]
            rank = self._ranks.get((symbols[left], symbols[right]))
            if rank is not None:
                heappush(queue, (rank, left, generation[left], generation[right]))

        for left in range(len(symbols) - 1):
            candidate(left)
        while queue:
            _, left, left_version, right_version = heappop(queue)
            right = following[left]
            if (right < 0 or not alive[left] or not alive[right] or
                    generation[left] != left_version or
                    generation[right] != right_version):
                continue
            symbols[left] += symbols[right]
            generation[left] += 1
            alive[right] = False
            successor = following[right]
            following[left] = successor
            if successor >= 0:
                previous[successor] = left
            candidate(previous[left])
            candidate(left)
        result = []
        current = 0
        while current >= 0:
            token_id = self._vocab.get(symbols[current])
            if token_id is None or token_id in self._control:
                raise ValueError("BPE produced a missing or control token")
            result.append(token_id)
            current = following[current]
        return result

    def encode(self, text: str, *, allowed_special: frozenset[str] = frozenset()) -> tuple[int, ...]:
        if (not isinstance(text, str) or len(text) > MAX_TEXT_BYTES or
                len(text.encode("utf-8")) > MAX_TEXT_BYTES):
            raise ValueError("invalid or oversized tokenizer input")
        if len(allowed_special) > 128 or not allowed_special.issubset(self._special):
            raise ValueError("unknown or unapproved special token")
        # GGUF qwen35 matches the local model oracle on raw Unicode input.
        # Do not silently collapse decomposed marks into precomposed letters.
        if self._pre == "qwen2":
            text = normalize("NFC", text)
        output: list[int] = []
        if self._automatic_bos is not None:
            output.append(self._automatic_bos)
        remaining = text
        while remaining:
            matches = [(position, -len(token), token)
                       for token in allowed_special
                       if (position := remaining.find(token)) >= 0]
            if matches:
                position, _, token = min(matches)
                ordinary, remaining = remaining[:position], remaining[position + len(token):]
            else:
                ordinary, remaining, token = remaining, "", None
            for piece in _qwen2_pieces(ordinary,
                                       include_marks=self._pre == "qwen35"):
                output.extend(self._merge_piece(piece))
            if token is not None:
                output.append(self._special[token])
        if self._automatic_eos is not None:
            output.append(self._automatic_eos)
        return tuple(output)

    def decode(self, ids: tuple[int, ...], *, skip_special: bool = False) -> str:
        if len(ids) > MAX_TEXT_BYTES:
            raise ValueError("token sequence exceeds supported bound")
        output: list[str] = []
        buffer = bytearray()
        size = 0

        def flush() -> None:
            if buffer:
                output.append(buffer.decode("utf-8"))
                buffer.clear()

        for index in ids:
            if type(index) is not int or index < 0 or index >= len(self._tokens):
                raise ValueError("token ID outside vocabulary")
            if index in self._control:
                flush()
                if not skip_special:
                    output.append(self._tokens[index])
                    size += len(self._tokens[index].encode("utf-8"))
            else:
                for symbol in self._tokens[index]:
                    if symbol not in _REVERSE_BYTES:
                        raise ValueError("token is not a byte-level BPE piece")
                    buffer.append(_REVERSE_BYTES[symbol])
                    size += 1
            if size > MAX_TEXT_BYTES:
                raise ValueError("decoded text exceeds supported bound")
        flush()
        return "".join(output)
