DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def validate_split_parameters(chunk_size, chunk_overlap):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be 0 or greater.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def _split_pieces(text, chunk_size, separators):
    if len(text) <= chunk_size:
        return [text]
    if not separators or separators[0] == "":
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    separator = separators[0]
    remaining = separators[1:]
    parts = text.split(separator)
    if len(parts) == 1:
        return _split_pieces(text, chunk_size, remaining)
    pieces = []
    for index, part in enumerate(parts):
        if index < len(parts) - 1:
            part += separator
        if not part:
            continue
        if len(part) <= chunk_size:
            pieces.append(part)
        else:
            pieces.extend(_split_pieces(part, chunk_size, remaining))
    return pieces


def split_text(text, chunk_size=500, chunk_overlap=50, separators=None):
    validate_split_parameters(chunk_size, chunk_overlap)
    if not text:
        return []
    if len(text) <= chunk_size:
        chunk = text.strip()
        return [chunk] if chunk else []
    active_separators = DEFAULT_SEPARATORS if separators is None else tuple(separators)
    pieces = _split_pieces(text, chunk_size, active_separators)
    chunks = []
    current = []
    current_length = 0
    for piece in pieces:
        piece_length = len(piece)
        if current and current_length + piece_length > chunk_size:
            chunk = "".join(current).strip()
            if chunk:
                chunks.append(chunk)
            overlap = []
            overlap_length = 0
            for previous in reversed(current):
                if overlap_length + len(previous) > chunk_overlap:
                    break
                overlap.insert(0, previous)
                overlap_length += len(previous)
            current = overlap
            current_length = overlap_length
            while current and current_length + piece_length > chunk_size:
                current_length -= len(current.pop(0))
        current.append(piece)
        current_length += piece_length
    if current:
        chunk = "".join(current).strip()
        if chunk:
            chunks.append(chunk)
    return chunks
