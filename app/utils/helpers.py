"""
Utility helpers demonstrating Python collections.

Explicitly uses:
  - collections.Counter
  - collections.defaultdict
  - collections.deque
  - sorted(), filter(), map()
  - List/dict comprehensions
"""
from collections import Counter, defaultdict, deque
from typing import List, Dict, Any


def count_word_frequency(text: str) -> Counter:
    """Returns a Counter of word frequencies in the text."""
    words = text.lower().split()
    return Counter(words)


def group_records_by_field(records: List[Dict], field: str) -> Dict[str, List[Dict]]:
    """Groups a list of dicts by a given field using defaultdict."""
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        key = str(record.get(field, "unknown"))
        grouped[key].append(record)
    return dict(grouped)


def sort_records(records: List[Dict], key: str, reverse: bool = True) -> List[Dict]:
    """Sorts a list of dict records by a given key using sorted()."""
    return sorted(records, key=lambda r: r.get(key, ""), reverse=reverse)


def filter_records(records: List[Dict], field: str, value: str) -> List[Dict]:
    """Filters records where field == value using filter()."""
    return list(filter(lambda r: str(r.get(field, "")).lower() == value.lower(), records))


def search_records(records: List[Dict], query: str, *fields: str) -> List[Dict]:
    """
    Case-insensitive substring search across specified fields.
    Uses list comprehension.
    """
    q = query.lower()
    return [
        r for r in records
        if any(q in str(r.get(f, "")).lower() for f in fields)
    ]


def rolling_window(items: List[Any], size: int) -> List[Any]:
    """Returns the last `size` items from a list using deque."""
    window: deque = deque(items, maxlen=size)
    return list(window)


def get_top_n(counter: Counter, n: int = 5) -> List[tuple]:
    """Returns the top N (value, count) pairs from a Counter."""
    return counter.most_common(n)


def flatten_entities(entity_dict: Dict[str, List[str]]) -> List[str]:
    """Flattens a dict of entity lists into a single list using list comprehension."""
    return [item for sublist in entity_dict.values() for item in sublist]
